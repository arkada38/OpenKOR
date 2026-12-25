//! Direct pure-Rust VFS-backed `.pl1` CFBF player profile and saved-game
//! orchestration over [`openkor_formats::cfbf::CfbfStorage`].
//!
//! Mirrors `Save_OpenStorage`, `Save_WriteEntry`, `Save_WriteGame`,
//! `Save_DeleteEntry` (`src/truck/game_shell.cpp`) and `Copter_LoadStreams`
//! (`src/truck/helicopter.cpp`) with lossless dual-locale CP1251 save name
//! preservation (`"Прицеп3"`, `"Б.СОХР"`, `"Helicopter"`, `"QSAVE"`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use openkor_formats::cfbf::{CfbfError, CfbfStorage, OpenMode};
use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_formats::ini::IniDocument;
use openkor_formats::wire::truck::{
    KeyBindings376, NamedStreamHdr256, Pl1Avatar8, Pl1StateStreamV6, Pl1TimeStream, SaveThumbHdr100,
};
use openkor_formats::wire::{LeReader, LeWriter, WireCodec, WireError};
use openkor_vfs::Vfs;

use crate::resource_table::{ResourceTableError, WorldResourceTable};

/// Root sub-storage containing named saved-game sub-storages.
pub const PL1_LIST_OF_GAMES: &str = "listofgames";
/// Root stream holding [`Pl1Avatar8`] (`logo_idx`, `photo_idx`).
pub const PL1_STREAM_SETTINGS: &str = "settings";
/// Root stream holding the 4-byte profile version (`i32`).
pub const PL1_STREAM_VER: &str = "ver";
/// Root stream holding primary keyboard/control device bindings (`NamedStreamHdr256` + `KeyBindings376`).
pub const PL1_STREAM_DEV_000: &str = "$dev_000";
/// Root stream holding secondary device bindings (`NamedStreamHdr256` + `KeyBindings376`).
pub const PL1_STREAM_DEV_001: &str = "$dev_001";

/// Save sub-storage stream holding the `AiWorld` `TOTL` save dump.
pub const SAVE_STREAM_XAI: &str = "XAI";
/// Save sub-storage stream holding [`Pl1TimeStream`] (24 bytes).
pub const SAVE_STREAM_ENV: &str = "env";
/// Save sub-storage stream holding [`Pl1StateStreamV6`] (28 bytes).
pub const SAVE_STREAM_STAT: &str = "stat";
/// Save sub-storage stream holding [`WorldResourceTable`] `anm` dump.
pub const SAVE_STREAM_ANM: &str = "anm";
/// Save sub-storage stream holding [`Pl1Thumbnail`] (`100 + 72 * 54 = 3988` bytes).
pub const SAVE_STREAM_CONT: &str = "cont";
/// Optional OpenKOR modular-vehicle remap stream (`[CAR_TYPES]` + `[VEHICLE_DESCRS]`).
/// Omitted completely from vanilla saves so retail `.pl1` files remain 100% byte-identical.
pub const SAVE_STREAM_OKOR_VEH: &str = "OKOR_VEH";

/// Retail save thumbnail dimensions (`Shell_WriteThumbnail(..., 72, 54, ...)`).
pub const THUMB_WIDTH: usize = 72;
pub const THUMB_HEIGHT: usize = 54;
pub const THUMB_PIXEL_BYTES: usize = THUMB_WIDTH * THUMB_HEIGHT;
pub const THUMB_STREAM_BYTES: usize = SaveThumbHdr100::WIRE_SIZE + THUMB_PIXEL_BYTES;

/// Maximum integer entries accepted in a `stat` stream (`Copter_LoadStreams` reads into `int o[10]`).
const MAX_STAT_FIELDS: usize = 10;

/// Typed errors returned by `.pl1` profile and save operations.
#[derive(Debug)]
pub enum Pl1SaveError {
    Cfbf(CfbfError),
    Wire(WireError),
    ResourceTable(ResourceTableError),
    InvalidStream(&'static str),
}

impl fmt::Display for Pl1SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cfbf(err) => write!(f, "pl1 CFBF error: {err}"),
            Self::Wire(err) => write!(f, "pl1 wire error: {err}"),
            Self::ResourceTable(err) => write!(f, "pl1 resource table error: {err}"),
            Self::InvalidStream(msg) => write!(f, "invalid pl1 stream: {msg}"),
        }
    }
}

impl std::error::Error for Pl1SaveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cfbf(err) => Some(err),
            Self::Wire(err) => Some(err),
            Self::ResourceTable(err) => Some(err),
            Self::InvalidStream(_) => None,
        }
    }
}

impl From<CfbfError> for Pl1SaveError {
    fn from(err: CfbfError) -> Self {
        Self::Cfbf(err)
    }
}

impl From<WireError> for Pl1SaveError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<ResourceTableError> for Pl1SaveError {
    fn from(err: ResourceTableError) -> Self {
        Self::ResourceTable(err)
    }
}

/// Root metadata streams from a `.pl1` player profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pl1ProfileMeta {
    pub avatar: Pl1Avatar8,
    pub version: i32,
}

/// Decoded `$dev_000` / `$dev_001` control binding stream (`632` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pl1DeviceBindings {
    pub raw_header: NamedStreamHdr256,
    pub bindings: KeyBindings376,
}

impl Pl1DeviceBindings {
    pub fn decode(bytes: &[u8]) -> Result<Self, Pl1SaveError> {
        let expected = NamedStreamHdr256::WIRE_SIZE + KeyBindings376::WIRE_SIZE;
        if bytes.len() != expected {
            return Err(Pl1SaveError::InvalidStream(
                "device bindings stream must be 632 bytes",
            ));
        }
        let mut r = LeReader::new(bytes);
        let raw_header = NamedStreamHdr256::decode_from(&mut r)?;
        let bindings = KeyBindings376::decode_from(&mut r)?;
        Ok(Self {
            raw_header,
            bindings,
        })
    }

    /// Decodes the CP1251 NUL-terminated device name directly from `raw_header`.
    #[must_use]
    pub fn device_name(&self) -> String {
        let nul = self
            .raw_header
            .name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.raw_header.name.len());
        decode_cp1251(&self.raw_header.name[..nul])
    }

    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut w =
            LeWriter::with_capacity(NamedStreamHdr256::WIRE_SIZE + KeyBindings376::WIRE_SIZE);
        self.raw_header.encode_to(&mut w);
        self.bindings.encode_to(&mut w);
        w.into_vec()
    }
}

/// Named save entry inside `listofgames`, carrying both UTF-8 and raw CP1251 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pl1SaveEntryName {
    pub utf8: String,
    pub cp1251: Vec<u8>,
}

/// Saved camera/cab/shell UI state (`stat` stream) with retail `Copter_LoadStreams`
/// modulo clamping (`src/truck/helicopter.cpp:1199-1210`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pl1GameState {
    pub cab_flag: i32,
    pub cam_mode: i32,
    pub wipers_flag: i32,
    pub val3: i32,
    pub val4: i32,
    pub shell_mode: i32,
}

impl Default for Pl1GameState {
    fn default() -> Self {
        Self {
            cab_flag: 0,
            cam_mode: 0,
            wipers_flag: 1,
            val3: 0,
            val4: 0,
            shell_mode: 0,
        }
    }
}

impl Pl1GameState {
    /// Decodes a `stat` stream matching `Copter_LoadStreams` (`int count`, then `count` `i32`s
    /// with default `o[2] = 1` and retail `% 2 / % 3 / % 2 / % 4 / % 3 / % 2` clamping).
    pub fn decode_stat(bytes: &[u8]) -> Result<Self, Pl1SaveError> {
        let mut r = LeReader::new(bytes);
        let count_raw = r.read_i32()?;
        if count_raw < 0 || (count_raw as usize) > MAX_STAT_FIELDS {
            return Err(Pl1SaveError::InvalidStream(
                "stat stream field count out of range (0..=10)",
            ));
        }
        let count = count_raw as usize;
        let mut o = [0i32; MAX_STAT_FIELDS];
        o[2] = 1; // retail default before partial read
        for slot in o.iter_mut().take(count) {
            *slot = r.read_i32()?;
        }
        Ok(Self {
            cab_flag: o[0] % 2,
            cam_mode: o[1] % 3,
            wipers_flag: o[2] % 2,
            val3: o[3] % 4,
            val4: o[4] % 3,
            shell_mode: o[5] % 2,
        })
    }

    #[must_use]
    pub const fn to_wire(self) -> Pl1StateStreamV6 {
        Pl1StateStreamV6 {
            count: 6,
            cab_flag: self.cab_flag,
            cam_mode: self.cam_mode,
            wipers_flag: self.wipers_flag,
            val3: self.val3,
            val4: self.val4,
            shell_mode: self.shell_mode,
        }
    }

    #[must_use]
    pub fn encode_stat(self) -> Vec<u8> {
        self.to_wire().to_bytes()
    }
}

/// Decoded `cont` save thumbnail (`SaveThumbHdr100` + optional `72 × 54` palette bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pl1Thumbnail {
    pub header: SaveThumbHdr100,
    pub pixels: Vec<u8>,
}

impl Pl1Thumbnail {
    /// Creates a valid blank `72 × 54` headless save thumbnail (`3988` bytes).
    #[must_use]
    pub fn blank() -> Self {
        Self {
            header: SaveThumbHdr100 {
                width: THUMB_WIDTH as u8,
                height: THUMB_HEIGHT as u8,
                ..SaveThumbHdr100::default()
            },
            pixels: vec![0u8; THUMB_PIXEL_BYTES],
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Pl1SaveError> {
        if bytes.len() < SaveThumbHdr100::WIRE_SIZE {
            return Err(Pl1SaveError::InvalidStream(
                "cont thumbnail shorter than 100-byte header",
            ));
        }
        let mut r = LeReader::new(bytes);
        let header = SaveThumbHdr100::decode_from(&mut r)?;
        let pixels = bytes[SaveThumbHdr100::WIRE_SIZE..].to_vec();
        Ok(Self { header, pixels })
    }

    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut w = LeWriter::with_capacity(SaveThumbHdr100::WIRE_SIZE + self.pixels.len());
        self.header.encode_to(&mut w);
        w.write_bytes(&self.pixels);
        w.into_vec()
    }
}

/// Saved `CarTypeCatalog` index mapping for one modular vehicle (`[CAR_TYPES]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OkorVehCarTypeEntry {
    pub vehicle_id: String,
    pub inherit_retail_name: String,
}

/// Saved `AiWorld::vehicles` index mapping for one modular vehicle descriptor (`[VEHICLE_DESCRS]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OkorVehDescrEntry {
    pub vehicle_id: String,
    pub paint_slot: i32,
    pub inherit_retail_name: String,
}

/// Conditional OpenKOR modular-vehicle index remap table persisted in CFBF stream `OKOR_VEH`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OkorVehMap {
    pub car_types: BTreeMap<usize, OkorVehCarTypeEntry>,
    pub vehicle_descrs: BTreeMap<usize, OkorVehDescrEntry>,
}

impl OkorVehMap {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.car_types.is_empty() && self.vehicle_descrs.is_empty()
    }

    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = String::new();
        out.push_str("[CAR_TYPES]\n");
        for (idx, entry) in &self.car_types {
            out.push_str(&format!(
                "{idx} = {}|{}\n",
                entry.vehicle_id, entry.inherit_retail_name
            ));
        }
        out.push_str("\n[VEHICLE_DESCRS]\n");
        for (idx, entry) in &self.vehicle_descrs {
            out.push_str(&format!(
                "{idx} = {}|{}|{}\n",
                entry.vehicle_id, entry.paint_slot, entry.inherit_retail_name
            ));
        }
        out.into_bytes()
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Pl1SaveError> {
        let doc = IniDocument::parse(bytes);
        let mut out = Self::default();
        for k_bytes in doc.section_keys(b"CAR_TYPES") {
            let Some(v_bytes) = doc.get_bytes(b"CAR_TYPES", k_bytes) else {
                continue;
            };
            let k_str = std::str::from_utf8(k_bytes)
                .map_err(|_| Pl1SaveError::InvalidStream("OKOR_VEH non-UTF8 CAR_TYPES key"))?;
            let v_str = std::str::from_utf8(v_bytes)
                .map_err(|_| Pl1SaveError::InvalidStream("OKOR_VEH non-UTF8 CAR_TYPES val"))?;
            let Ok(idx) = k_str.trim().parse::<usize>() else {
                continue;
            };
            let mut parts = v_str.split('|');
            let Some(vehicle_id) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let inherit_retail_name = parts.next().map_or("", str::trim).to_owned();
            out.car_types.insert(
                idx,
                OkorVehCarTypeEntry {
                    vehicle_id: vehicle_id.to_owned(),
                    inherit_retail_name,
                },
            );
        }
        for k_bytes in doc.section_keys(b"VEHICLE_DESCRS") {
            let Some(v_bytes) = doc.get_bytes(b"VEHICLE_DESCRS", k_bytes) else {
                continue;
            };
            let k_str = std::str::from_utf8(k_bytes)
                .map_err(|_| Pl1SaveError::InvalidStream("OKOR_VEH non-UTF8 VEHICLE_DESCRS key"))?;
            let v_str = std::str::from_utf8(v_bytes)
                .map_err(|_| Pl1SaveError::InvalidStream("OKOR_VEH non-UTF8 VEHICLE_DESCRS val"))?;
            let Ok(idx) = k_str.trim().parse::<usize>() else {
                continue;
            };
            let mut parts = v_str.split('|');
            let Some(vehicle_id) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let paint_slot = parts
                .next()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(0)
                .clamp(0, 5);
            let inherit_retail_name = parts.next().map_or("", str::trim).to_owned();
            out.vehicle_descrs.insert(
                idx,
                OkorVehDescrEntry {
                    vehicle_id: vehicle_id.to_owned(),
                    paint_slot,
                    inherit_retail_name,
                },
            );
        }
        Ok(out)
    }
}

/// Complete five-stream payload (plus optional `OKOR_VEH` remap stream) of a single `.pl1`
/// saved game (`listofgames/<saveName>`).
#[derive(Debug, Clone, PartialEq)]
pub struct Pl1SaveStreams {
    /// Raw `XAI` (`TOTL`) bytes consumed/produced by `openkor_ai::world::AiWorld`.
    pub xai_bytes: Vec<u8>,
    /// Weather/clock time stream (`env`, 24 bytes).
    pub env: Pl1TimeStream,
    /// Optional cab/camera/wipers/shell state (`stat`, 28 bytes; defaults when absent).
    pub stat: Pl1GameState,
    /// Parked world resource table (`anm`).
    pub resources: WorldResourceTable,
    /// Optional save thumbnail (`cont`, 3988 bytes).
    pub thumbnail: Option<Pl1Thumbnail>,
    /// Conditional modular-vehicle remap stream (`OKOR_VEH`), omitted when vanilla-only.
    pub okor_veh: Option<OkorVehMap>,
}

/// High-level VFS-backed wrapper over a `.pl1` CFBF player profile.
pub struct Pl1Profile {
    root: CfbfStorage,
}

impl Pl1Profile {
    /// Opens an existing `.pl1` profile through [`Vfs`].
    pub fn open(vfs: Arc<dyn Vfs>, path: &str, mode: OpenMode) -> Result<Self, Pl1SaveError> {
        let root = CfbfStorage::open(vfs, path, mode)?;
        Ok(Self { root })
    }

    /// Creates a new writable `.pl1` profile through [`Vfs`], initializing and committing `listofgames`.
    pub fn create(vfs: Arc<dyn Vfs>, path: &str) -> Result<Self, Pl1SaveError> {
        let root = CfbfStorage::create(vfs, path)?;
        let _ = root.create_sub(PL1_LIST_OF_GAMES)?;
        root.commit()?;
        Ok(Self { root })
    }

    /// Flushes dirty CFBF changes back through the backing [`Vfs`].
    pub fn commit(&self) -> Result<(), Pl1SaveError> {
        Ok(self.root.commit()?)
    }

    /// Reads root `settings` (`Pl1Avatar8`, tolerating legacy 4-byte streams per `game_shell.cpp:5038`)
    /// and `ver` (`i32`) streams if present.
    pub fn read_metadata(&self) -> Result<Pl1ProfileMeta, Pl1SaveError> {
        let avatar = match self.root.read_stream_all(PL1_STREAM_SETTINGS) {
            Ok(bytes) => {
                if bytes.len() < 4 {
                    return Err(Pl1SaveError::InvalidStream(
                        "settings stream shorter than 4 bytes",
                    ));
                }
                let mut r = LeReader::new(&bytes);
                let logo_idx = r.read_i32()?;
                let photo_idx = if bytes.len() >= 8 { r.read_i32()? } else { 0 };
                Pl1Avatar8 {
                    logo_idx,
                    photo_idx,
                }
            }
            Err(CfbfError::NotFound) => Pl1Avatar8::default(),
            Err(err) => return Err(err.into()),
        };
        let version = match self.root.read_stream_all(PL1_STREAM_VER) {
            Ok(bytes) => {
                if bytes.len() != 4 {
                    return Err(Pl1SaveError::InvalidStream("ver stream must be 4 bytes"));
                }
                LeReader::new(&bytes).read_i32()?
            }
            Err(CfbfError::NotFound) => 0,
            Err(err) => return Err(err.into()),
        };
        Ok(Pl1ProfileMeta { avatar, version })
    }

    /// Writes root `settings` and `ver` streams and commits immediately.
    pub fn write_metadata(&self, meta: Pl1ProfileMeta) -> Result<(), Pl1SaveError> {
        write_stream_exact(&self.root, PL1_STREAM_SETTINGS, &meta.avatar.to_bytes())?;
        write_stream_exact(&self.root, PL1_STREAM_VER, &meta.version.to_le_bytes())?;
        self.root.commit()?;
        Ok(())
    }

    /// Reads a device bindings stream (e.g., [`PL1_STREAM_DEV_000`]) if present.
    pub fn read_device_bindings(
        &self,
        stream_name: &str,
    ) -> Result<Option<Pl1DeviceBindings>, Pl1SaveError> {
        match self.root.read_stream_all(stream_name) {
            Ok(bytes) => Ok(Some(Pl1DeviceBindings::decode(&bytes)?)),
            Err(CfbfError::NotFound) => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Writes a device bindings stream (e.g., [`PL1_STREAM_DEV_000`]) and commits immediately.
    pub fn write_device_bindings(
        &self,
        stream_name: &str,
        bindings: &Pl1DeviceBindings,
    ) -> Result<(), Pl1SaveError> {
        write_stream_exact(&self.root, stream_name, &bindings.encode())?;
        self.root.commit()?;
        Ok(())
    }

    /// Lists all save sub-storages inside `listofgames` in exact CFBF directory order.
    pub fn list_saves(&self) -> Result<Vec<Pl1SaveEntryName>, Pl1SaveError> {
        let list = match self.root.open_sub(PL1_LIST_OF_GAMES, OpenMode::Read) {
            Ok(sub) => sub,
            Err(CfbfError::NotFound) => return Ok(Vec::new()),
            Err(err) => return Err(err.into()),
        };
        let mut out = Vec::new();
        for entry in list.list_entries()? {
            if entry.is_storage {
                out.push(Pl1SaveEntryName {
                    utf8: entry.name_utf8,
                    cp1251: entry.name_cp1251,
                });
            }
        }
        Ok(out)
    }

    /// Loads all five save streams from `listofgames/<save_name>` (UTF-8 name encoded to CP1251).
    pub fn load_save(&self, save_name: &str) -> Result<Pl1SaveStreams, Pl1SaveError> {
        let cp = encode_cp1251(save_name);
        self.load_save_cp1251(&cp)
    }

    /// Loads all five save streams from `listofgames/<save_name_cp1251>`.
    pub fn load_save_cp1251(
        &self,
        save_name_cp1251: &[u8],
    ) -> Result<Pl1SaveStreams, Pl1SaveError> {
        let list = self.root.open_sub(PL1_LIST_OF_GAMES, OpenMode::Read)?;
        let entry = list.open_sub_cp1251(save_name_cp1251, OpenMode::Read)?;

        let xai_bytes = entry.read_stream_all(SAVE_STREAM_XAI)?;
        let env_bytes = entry.read_stream_all(SAVE_STREAM_ENV)?;
        let env = Pl1TimeStream::decode_exact(&env_bytes)?;

        let stat = match entry.read_stream_all(SAVE_STREAM_STAT) {
            Ok(bytes) => Pl1GameState::decode_stat(&bytes)?,
            Err(CfbfError::NotFound) => Pl1GameState::default(),
            Err(err) => return Err(err.into()),
        };

        let anm_bytes = entry.read_stream_all(SAVE_STREAM_ANM)?;
        let resources = WorldResourceTable::decode_anm(&anm_bytes)?;

        let thumbnail = match entry.read_stream_all(SAVE_STREAM_CONT) {
            Ok(bytes) => Some(Pl1Thumbnail::decode(&bytes)?),
            Err(CfbfError::NotFound) => None,
            Err(err) => return Err(err.into()),
        };

        let okor_veh = match entry.read_stream_all(SAVE_STREAM_OKOR_VEH) {
            Ok(bytes) => Some(OkorVehMap::decode(&bytes)?),
            Err(CfbfError::NotFound) => None,
            Err(err) => return Err(err.into()),
        };

        Ok(Pl1SaveStreams {
            xai_bytes,
            env,
            stat,
            resources,
            thumbnail,
            okor_veh,
        })
    }

    /// Writes all five save streams into `listofgames/<save_name>` (`Save_WriteEntry` / `Save_WriteGame`)
    /// and commits the backing `.pl1` file if VFS-backed.
    pub fn write_save(
        &self,
        save_name: &str,
        streams: &Pl1SaveStreams,
    ) -> Result<(), Pl1SaveError> {
        let cp = encode_cp1251(save_name);
        self.write_save_cp1251(&cp, streams)
    }

    /// Writes all five save streams into `listofgames/<save_name_cp1251>` and commits.
    pub fn write_save_cp1251(
        &self,
        save_name_cp1251: &[u8],
        streams: &Pl1SaveStreams,
    ) -> Result<(), Pl1SaveError> {
        let list = match self.root.open_sub(PL1_LIST_OF_GAMES, OpenMode::ReadWrite) {
            Ok(sub) => sub,
            Err(CfbfError::NotFound) => self.root.create_sub(PL1_LIST_OF_GAMES)?,
            Err(err) => return Err(err.into()),
        };

        // Recreate entry cleanly (`Ht2Storage_CreateSub` replaces existing entry).
        let entry = list.create_sub_cp1251(save_name_cp1251)?;
        write_stream_exact(&entry, SAVE_STREAM_XAI, &streams.xai_bytes)?;
        write_stream_exact(&entry, SAVE_STREAM_ENV, &streams.env.to_bytes())?;
        write_stream_exact(&entry, SAVE_STREAM_STAT, &streams.stat.encode_stat())?;
        write_stream_exact(&entry, SAVE_STREAM_ANM, &streams.resources.encode_anm())?;
        let thumb_bytes = match &streams.thumbnail {
            Some(t) => t.encode(),
            None => Pl1Thumbnail::blank().encode(),
        };
        write_stream_exact(&entry, SAVE_STREAM_CONT, &thumb_bytes)?;
        if let Some(ref okor_veh) = streams.okor_veh
            && !okor_veh.is_empty()
        {
            write_stream_exact(&entry, SAVE_STREAM_OKOR_VEH, &okor_veh.encode())?;
        }
        self.root.commit()?;
        Ok(())
    }

    /// Deletes a named save entry from `listofgames` (`Save_DeleteEntry`) and commits.
    pub fn delete_save(&self, save_name: &str) -> Result<(), Pl1SaveError> {
        let cp = encode_cp1251(save_name);
        self.delete_save_cp1251(&cp)
    }

    /// Deletes a CP1251-named save entry from `listofgames` and commits.
    pub fn delete_save_cp1251(&self, save_name_cp1251: &[u8]) -> Result<(), Pl1SaveError> {
        let list = self.root.open_sub(PL1_LIST_OF_GAMES, OpenMode::ReadWrite)?;
        list.destroy_entry_cp1251(save_name_cp1251)?;
        self.root.commit()?;
        Ok(())
    }
}

fn write_stream_exact(storage: &CfbfStorage, name: &str, data: &[u8]) -> Result<(), Pl1SaveError> {
    let mut stm = storage.create_stream(name)?;
    let written = stm.write(data)?;
    if written != data.len() {
        return Err(Pl1SaveError::InvalidStream("short write to CFBF stream"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_vfs::{HostFs, MemoryVfs};

    use super::*;

    fn optional_retail_game_dir() -> Option<PathBuf> {
        let dir = PathBuf::from(std::env::var_os("OPENKOR_GAME_DIR")?);
        dir.join("DRIVER.pl1").is_file().then_some(dir)
    }

    #[test]
    fn stat_clamping_matches_copter_load_streams() {
        // Count=6 with out-of-range values gets retail modulo clamping.
        let wire = Pl1StateStreamV6 {
            count: 6,
            cab_flag: 3,
            cam_mode: 5,
            wipers_flag: 2,
            val3: 7,
            val4: 4,
            shell_mode: 3,
        };
        let dec = Pl1GameState::decode_stat(&wire.to_bytes()).unwrap();
        assert_eq!(dec.cab_flag, 1);
        assert_eq!(dec.cam_mode, 2);
        assert_eq!(dec.wipers_flag, 0);
        assert_eq!(dec.val3, 3);
        assert_eq!(dec.val4, 1);
        assert_eq!(dec.shell_mode, 1);

        // Partial count=2 keeps retail default wipers_flag=1 (`o[2] = 1`).
        let mut w = LeWriter::new();
        w.write_i32(2);
        w.write_i32(1);
        w.write_i32(2);
        let partial = Pl1GameState::decode_stat(w.as_slice()).unwrap();
        assert_eq!(partial.cab_flag, 1);
        assert_eq!(partial.cam_mode, 2);
        assert_eq!(partial.wipers_flag, 1);

        // Edge counts: 0, 10, negative count, and truncated payload.
        assert_eq!(
            Pl1GameState::decode_stat(&0i32.to_le_bytes()).unwrap(),
            Pl1GameState::default()
        );
        let mut max10 = LeWriter::new();
        max10.write_i32(10);
        for v in [-3, -5, 0, -7, 4, 1, 0, 0, 0, 0] {
            max10.write_i32(v);
        }
        let neg = Pl1GameState::decode_stat(max10.as_slice()).unwrap();
        assert_eq!(neg.cab_flag, -1);
        assert_eq!(neg.cam_mode, -2);
        assert_eq!(neg.wipers_flag, 0);
        assert_eq!(neg.val3, -3);
        assert_eq!(neg.val4, 1);
        assert_eq!(neg.shell_mode, 1);

        assert!(matches!(
            Pl1GameState::decode_stat(&(-1i32).to_le_bytes()),
            Err(Pl1SaveError::InvalidStream(_))
        ));
        assert!(matches!(
            Pl1GameState::decode_stat(&6i32.to_le_bytes()),
            Err(Pl1SaveError::Wire(WireError::UnexpectedEof { .. }))
        ));

        // Out-of-range count rejected safely.
        let mut bad = LeWriter::new();
        bad.write_i32(11);
        assert!(matches!(
            Pl1GameState::decode_stat(bad.as_slice()),
            Err(Pl1SaveError::InvalidStream(_))
        ));
    }

    #[test]
    fn legacy_4byte_settings_commit_and_readonly_and_optional_streams() {
        let mem_vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
        // `create` and `write_metadata` commit immediately before dropping.
        let prof = Pl1Profile::create(Arc::clone(&mem_vfs), "META.pl1").unwrap();
        let meta = Pl1ProfileMeta {
            avatar: Pl1Avatar8 {
                logo_idx: 3,
                photo_idx: 7,
            },
            version: 2,
        };
        prof.write_metadata(meta).unwrap();
        let ro = Pl1Profile::open(Arc::clone(&mem_vfs), "META.pl1", OpenMode::Read).unwrap();
        assert_eq!(ro.read_metadata().unwrap(), meta);
        assert!(matches!(
            ro.write_metadata(meta),
            Err(Pl1SaveError::Cfbf(CfbfError::ReadOnly))
        ));

        // Legacy 4-byte `settings` stream and save without optional `stat`/`cont` streams.
        let raw = CfbfStorage::create(Arc::clone(&mem_vfs), "LEGACY.pl1").unwrap();
        raw.create_stream(PL1_STREAM_SETTINGS)
            .unwrap()
            .write(&5i32.to_le_bytes())
            .unwrap();
        let list = raw.create_sub(PL1_LIST_OF_GAMES).unwrap();
        let save = list.create_sub("Minimal").unwrap();
        save.create_stream(SAVE_STREAM_XAI)
            .unwrap()
            .write(b"TOTL")
            .unwrap();
        save.create_stream(SAVE_STREAM_ENV)
            .unwrap()
            .write(&Pl1TimeStream::default().to_bytes())
            .unwrap();
        save.create_stream(SAVE_STREAM_ANM)
            .unwrap()
            .write(&WorldResourceTable::new().encode_anm())
            .unwrap();
        raw.commit().unwrap();

        let leg = Pl1Profile::open(mem_vfs, "LEGACY.pl1", OpenMode::Read).unwrap();
        let leg_meta = leg.read_metadata().unwrap();
        assert_eq!(leg_meta.avatar.logo_idx, 5);
        assert_eq!(leg_meta.avatar.photo_idx, 0);
        let min_save = leg.load_save("Minimal").unwrap();
        assert_eq!(min_save.stat, Pl1GameState::default());
        assert!(min_save.thumbnail.is_none());
    }

    #[test]
    fn retail_driver_pl1_loads_all_saves_and_round_trips_via_vfs() {
        let Some(dir) = optional_retail_game_dir() else {
            return;
        };

        let host_fs: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&dir));
        let profile = Pl1Profile::open(Arc::clone(&host_fs), "DRIVER.pl1", OpenMode::Read).unwrap();

        let meta = profile.read_metadata().unwrap();
        assert!(meta.version >= 0);

        if let Some(dev0) = profile.read_device_bindings(PL1_STREAM_DEV_000).unwrap() {
            assert_eq!(dev0.encode().len(), 632);
        }

        let saves = profile.list_saves().unwrap();
        if saves.is_empty() {
            return;
        }

        // Decode every save in DRIVER.pl1 and verify `anm` + `env` + `stat` + `cont`.
        for entry in &saves {
            let loaded = profile.load_save_cp1251(&entry.cp1251).unwrap();
            assert!(
                !loaded.xai_bytes.is_empty(),
                "save '{}' had empty XAI",
                entry.utf8
            );
            assert!(
                loaded.env.hour.is_finite()
                    && loaded.env.day_scaled.is_finite()
                    && loaded.env.weather_speed.is_finite(),
                "save '{}' had non-finite env",
                entry.utf8
            );
            assert!(
                loaded.resources.entry_count() > 0,
                "save '{}' had empty anm resource table",
                entry.utf8
            );
            let thumb = loaded
                .thumbnail
                .as_ref()
                .expect("retail save must contain cont thumbnail");
            assert_eq!(thumb.header.width as usize, THUMB_WIDTH);
            assert_eq!(thumb.header.height as usize, THUMB_HEIGHT);
            assert_eq!(thumb.pixels.len(), THUMB_PIXEL_BYTES);

            // Re-encoding `anm` must decode back to an identical resource table.
            let anm_reencoded = loaded.resources.encode_anm();
            let anm_redecoded = WorldResourceTable::decode_anm(&anm_reencoded).unwrap();
            assert_eq!(anm_redecoded, loaded.resources);
        }

        // Write a full round-trip copy into a VFS-backed MemoryFs (including Cyrillic save name + delete).
        let heli = profile.load_save("Helicopter").unwrap();
        let trailer3 = profile.load_save("Прицеп3").unwrap();
        assert!((heli.env.hour - 12.254318475472).abs() < 1e-6);
        assert!((trailer3.env.hour - 1.443621001749).abs() < 1e-6);

        let mem_fs = Arc::new(MemoryVfs::new());
        let mem_vfs: Arc<dyn Vfs> = mem_fs;
        let out_profile = Pl1Profile::create(Arc::clone(&mem_vfs), "TEST.pl1").unwrap();
        out_profile.write_metadata(meta).unwrap();
        out_profile.write_save("Helicopter", &heli).unwrap();
        out_profile.write_save("Прицеп3", &trailer3).unwrap();
        out_profile.write_save("TempToDelete", &heli).unwrap();
        out_profile.delete_save("TempToDelete").unwrap();

        // Re-open from VFS and verify byte/structural parity.
        let reopened = Pl1Profile::open(mem_vfs, "TEST.pl1", OpenMode::Read).unwrap();
        assert_eq!(reopened.read_metadata().unwrap(), meta);
        let reopened_names: Vec<String> = reopened
            .list_saves()
            .unwrap()
            .into_iter()
            .map(|s| s.utf8)
            .collect();
        assert_eq!(reopened_names.len(), 2);
        assert!(reopened_names.contains(&"Helicopter".to_owned()));
        assert!(reopened_names.contains(&"Прицеп3".to_owned()));

        let heli_rt = reopened.load_save("Helicopter").unwrap();
        assert_eq!(heli_rt.xai_bytes, heli.xai_bytes);
        assert_eq!(heli_rt.env, heli.env);
        assert_eq!(heli_rt.stat, heli.stat);
        assert_eq!(heli_rt.resources, heli.resources);
        assert_eq!(heli_rt.thumbnail, heli.thumbnail);

        let tr3_rt = reopened.load_save("Прицеп3").unwrap();
        assert_eq!(tr3_rt.xai_bytes, trailer3.xai_bytes);
        assert_eq!(tr3_rt.env, trailer3.env);
        assert_eq!(tr3_rt.resources, trailer3.resources);
    }

    #[test]
    fn write_device_bindings_roundtrips_dev_000_stream() {
        let mem: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
        let prof = Pl1Profile::create(Arc::clone(&mem), "BIND.pl1").unwrap();
        let mut hdr = NamedStreamHdr256::default();
        hdr.name[..8].copy_from_slice(b"Keyboard");
        let mut kb = KeyBindings376::default();
        kb.primary_keys[0] = 0x26;
        kb.primary_keys[1] = b'J' as i32;
        kb.secondary_keys[2] = 0x27;
        let dev = Pl1DeviceBindings {
            raw_header: hdr,
            bindings: kb,
        };
        prof.write_device_bindings(PL1_STREAM_DEV_000, &dev)
            .unwrap();

        let reopened = Pl1Profile::open(mem, "BIND.pl1", OpenMode::Read).unwrap();
        let read_back = reopened
            .read_device_bindings(PL1_STREAM_DEV_000)
            .unwrap()
            .expect("$dev_000 present");
        assert_eq!(read_back, dev);
        assert_eq!(read_back.device_name(), "Keyboard");
    }
}
