//! Pure-Rust deterministic world resource table (`ResourcesTable`) and binary
//! `anm` stream codec matching `src/engine/framework.cpp`.
//!
//! Manages the retail `400 × 500` resource grid (`row = id / 1000`,
//! `slot = id % 1000`), per-module `ResTable` membership (`ActiveInScene` vs
//! `Parked`), memory budget (`total_bytes`), charge/unload lifecycle callbacks,
//! and exact little-endian `anm` serialization for `.pl1` save files.

use std::collections::BTreeMap;
use std::fmt;

use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_formats::wire::{LeReader, LeWriter, WireError};

/// Maximum number of resource rows (`id / 1000`) in retail `ResourcesTable`.
pub const MAX_RESOURCE_ROWS: usize = 400;
/// Maximum number of slots per row (`id % 1000`) in retail `ResourcesTable`.
pub const MAX_RESOURCE_SLOTS: usize = 500;
/// Maximum number of resource entries bound to a single module (`ResTable::items`).
pub const MAX_MODULE_ITEMS: usize = 1000;
/// Wire size of `VehicleResDesc300`, whose trailing 4 bytes (`296..300`) are
/// zeroed on disk (`Resource_Write` at `src/engine/framework.cpp:552`).
pub const VEHICLE_RES_DESC_WIRE_SIZE: usize = 300;
/// Upper bound on encoded module name length in `anm` streams (retail buffer is 32 bytes).
const MAX_ANM_MODULE_NAME_BYTES: usize = 256;
/// Upper bound on a single resource payload blob in `anm` streams (guards untrusted `.pl1` files).
const MAX_ANM_ENTRY_DATA_BYTES: usize = 16 * 1024 * 1024;

/// Lifecycle state of a single [`ResourceEntry`] (`FwResEntry::status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum ResourceStatus {
    /// Newly created entry without payload (`status == 0`).
    #[default]
    Uninit = 0,
    /// Charged into the live scene (`status == 1`, `ResTable_Charge`).
    Active = 1,
    /// Parked in data-only form (`status == 2`, `Resources_SetData` / `Resource_Read` / `Resource_Load`).
    Parked = 2,
}

/// Lifecycle state of a per-module [`ModuleResourceTable`] (`ResTable::state`).
///
/// Retail naming note (`src/engine/framework.cpp:615-645`):
/// - A freshly created module table starts at `Parked` (`2`).
/// - `ResTable_Unload` (`activate_module`) transitions `2 -> 1` (`ActiveInScene`)
///   and charges its non-flagged entries into live world objects.
/// - `ResTable_Load` (`deactivate_module`) transitions `1 -> 2` (`Parked`)
///   and unloads its active entries back into parked data form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum ModuleResState {
    /// Module is active in the scene (`ResTable::state == 1`).
    ActiveInScene = 1,
    /// Module is parked / not currently active in the scene (`ResTable::state == 2`).
    #[default]
    Parked = 2,
}

/// Outcome of [`WorldResourceTable::charge_entry`] (`ResTable_Charge`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChargeOutcome {
    /// Skipped because the owning module is `Parked` or entry status is not `Parked`.
    Skipped,
    /// Skipped due to `total_bytes < entry.size`; creation callback invoked with `create = false`.
    InsufficientBudget,
    /// Entry charged against `total_bytes`, marked `Active`, and creation callback invoked with `create = true`.
    Charged,
}

/// Typed errors returned by [`WorldResourceTable`] operations and `anm` decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceTableError {
    RowOutOfRange(usize),
    SlotOutOfRange { id: i32, slot: usize },
    NegativeId(i32),
    RowMissing(usize),
    EntryAlreadyExists(i32),
    EntryNotFound(i32),
    EntryLocked(i32),
    ModuleTableFull { module: String },
    InvalidAnm(&'static str),
    Wire(WireError),
}

impl fmt::Display for ResourceTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowOutOfRange(r) => {
                write!(f, "resource row {r} out of range (0..{MAX_RESOURCE_ROWS})")
            }
            Self::SlotOutOfRange { id, slot } => {
                write!(
                    f,
                    "resource id {id} slot {slot} out of range (0..{MAX_RESOURCE_SLOTS})"
                )
            }
            Self::NegativeId(id) => write!(f, "negative resource id {id}"),
            Self::RowMissing(r) => write!(f, "resource row {r} has not been allocated"),
            Self::EntryAlreadyExists(id) => write!(f, "resource entry {id} already exists"),
            Self::EntryNotFound(id) => write!(f, "resource entry {id} not found"),
            Self::EntryLocked(id) => write!(f, "resource entry {id} is locked during charge"),
            Self::ModuleTableFull { module } => {
                write!(
                    f,
                    "module resource table '{module}' exceeded {MAX_MODULE_ITEMS} items"
                )
            }
            Self::InvalidAnm(msg) => write!(f, "invalid anm stream: {msg}"),
            Self::Wire(err) => write!(f, "anm wire decode error: {err}"),
        }
    }
}

impl std::error::Error for ResourceTableError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Wire(err) => Some(err),
            _ => None,
        }
    }
}

impl From<WireError> for ResourceTableError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

/// Single entry in [`WorldResourceTable`] (`FwResEntry`).
///
/// In retail `FwResEntry`, `locked` and `instance` occupy a single union slot:
/// an entry is locked iff `live_handle != 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceEntry {
    pub id: i32,
    pub status: ResourceStatus,
    pub data: Vec<u8>,
    pub module_name: Option<String>,
    pub size: u32,
    pub flags: u32,
    /// Opaque host entity handle (`FwResEntry::instance` / `locked` union).
    pub live_handle: u64,
}

impl ResourceEntry {
    #[must_use]
    pub const fn new(id: i32) -> Self {
        Self {
            id,
            status: ResourceStatus::Uninit,
            data: Vec::new(),
            module_name: None,
            size: 0,
            flags: 0,
            live_handle: 0,
        }
    }

    /// Returns `true` when a live host entity is attached (`FwResEntry::locked != 0`).
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        self.live_handle != 0
    }
}

/// Per-module resource membership table (`ResTable`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleResourceTable {
    pub state: ModuleResState,
    items: Vec<Option<i32>>,
}

impl Default for ModuleResourceTable {
    fn default() -> Self {
        Self {
            state: ModuleResState::Parked,
            items: Vec::new(),
        }
    }
}

impl ModuleResourceTable {
    /// Returns the active resource IDs in deterministic slot order (`0..1000`).
    pub fn item_ids(&self) -> Vec<i32> {
        self.items.iter().flatten().copied().collect()
    }

    fn insert(&mut self, id: i32, module_name: &str) -> Result<(), ResourceTableError> {
        if let Some(slot) = self.items.iter_mut().find(|s| s.is_none()) {
            *slot = Some(id);
            return Ok(());
        }
        if self.items.len() >= MAX_MODULE_ITEMS {
            return Err(ResourceTableError::ModuleTableFull {
                module: module_name.to_owned(),
            });
        }
        self.items.push(Some(id));
        Ok(())
    }

    fn remove(&mut self, id: i32) -> bool {
        for slot in &mut self.items {
            if *slot == Some(id) {
                *slot = None;
                return true;
            }
        }
        false
    }
}

/// Pure-Rust `400 × 500` resource table matching `ResourcesTable` (`src/engine/framework.cpp`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldResourceTable {
    rows: Vec<Option<Vec<Option<ResourceEntry>>>>,
    modules: BTreeMap<String, ModuleResourceTable>,
    pub total_bytes: u32,
    pub pending_count: i32,
}

impl Default for WorldResourceTable {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldResourceTable {
    /// Creates an empty `WorldResourceTable` with `total_bytes = 0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rows: vec![None; MAX_RESOURCE_ROWS],
            modules: BTreeMap::new(),
            total_bytes: 0,
            pending_count: 0,
        }
    }

    /// Creates an empty `WorldResourceTable` with an explicit memory budget (`g_67b738`).
    #[must_use]
    pub fn with_budget(total_bytes: u32) -> Self {
        let mut table = Self::new();
        table.total_bytes = total_bytes;
        table
    }

    /// Clears all rows, module tables, and `pending_count` (`Resources_FreeAll`).
    pub fn clear_all(&mut self) {
        self.rows.fill(None);
        self.modules.clear();
        self.pending_count = 0;
    }

    /// Splits a retail resource ID into `(row, slot)` validating bounds.
    fn split_id(id: i32) -> Result<(usize, usize), ResourceTableError> {
        if id < 0 {
            return Err(ResourceTableError::NegativeId(id));
        }
        let row = (id / 1000) as usize;
        let slot = (id % 1000) as usize;
        if row >= MAX_RESOURCE_ROWS {
            return Err(ResourceTableError::RowOutOfRange(row));
        }
        if slot >= MAX_RESOURCE_SLOTS {
            return Err(ResourceTableError::SlotOutOfRange { id, slot });
        }
        Ok((row, slot))
    }

    /// Allocates row `row` (`0..400`) if not already present (`Resources_NewRow`).
    /// Returns `Ok(true)` when newly allocated, `Ok(false)` if it already existed.
    pub fn ensure_row(&mut self, row: usize) -> Result<bool, ResourceTableError> {
        if row >= MAX_RESOURCE_ROWS {
            return Err(ResourceTableError::RowOutOfRange(row));
        }
        if self.rows[row].is_some() {
            return Ok(false);
        }
        self.rows[row] = Some(vec![None; MAX_RESOURCE_SLOTS]);
        Ok(true)
    }

    #[must_use]
    pub fn has_row(&self, row: usize) -> bool {
        row < MAX_RESOURCE_ROWS && self.rows[row].is_some()
    }

    #[must_use]
    pub fn module_state(&self, name: &str) -> Option<ModuleResState> {
        self.modules.get(name).map(|m| m.state)
    }

    /// Returns all currently `ActiveInScene` module names in deterministic order.
    #[must_use]
    pub fn active_module_names(&self) -> Vec<&str> {
        self.modules
            .iter()
            .filter(|(_, m)| m.state == ModuleResState::ActiveInScene)
            .map(|(k, _)| k.as_str())
            .collect()
    }

    pub fn ensure_module(&mut self, name: &str) -> &mut ModuleResourceTable {
        self.modules.entry(name.to_owned()).or_default()
    }

    pub fn set_module_state(&mut self, name: &str, state: ModuleResState) {
        self.ensure_module(name).state = state;
    }

    /// Creates entry `id` and binds it to `module_name` (`Resources_Create`).
    pub fn create_entry(
        &mut self,
        id: i32,
        module_name: &str,
    ) -> Result<ResourceStatus, ResourceTableError> {
        let (row, slot) = Self::split_id(id)?;
        let row_vec = self.rows[row]
            .as_mut()
            .ok_or(ResourceTableError::RowMissing(row))?;
        if row_vec[slot].is_some() {
            return Err(ResourceTableError::EntryAlreadyExists(id));
        }
        row_vec[slot] = Some(ResourceEntry::new(id));
        if let Err(err) = self.bind_module(id, module_name) {
            if let Some(r) = self.rows[row].as_mut() {
                r[slot] = None;
            }
            return Err(err);
        }
        Ok(ResourceStatus::Uninit)
    }

    /// Looks up an entry by resource `id` (`Resources_Get`).
    #[must_use]
    pub fn get(&self, id: i32) -> Option<&ResourceEntry> {
        let (row, slot) = Self::split_id(id).ok()?;
        self.rows[row].as_ref()?[slot].as_ref()
    }

    /// Mutably looks up an entry by resource `id` (`Resources_Get`).
    pub fn get_mut(&mut self, id: i32) -> Option<&mut ResourceEntry> {
        let (row, slot) = Self::split_id(id).ok()?;
        self.rows[row].as_mut()?[slot].as_mut()
    }

    /// Merges decoded entries from `other` into pre-allocated rows of `self` without
    /// re-serializing `anm` bytes (`Resources_Read(reset=0)` parity).
    pub fn merge_from(&mut self, other: &Self) -> Result<usize, ResourceTableError> {
        let mut loaded = 0usize;
        for entry in other.iter_entries() {
            let (row, slot) = Self::split_id(entry.id)?;
            if self.rows[row].is_none() {
                continue;
            }
            if let Some(mod_name) = entry.module_name.as_deref() {
                let _ = self.create_entry(entry.id, mod_name)?;
                let _ = self.set_data(entry.id, mod_name, entry.data.clone())?;
                if let Some(dst) = self.rows[row].as_mut().and_then(|r| r[slot].as_mut()) {
                    dst.flags = entry.flags;
                    dst.size = entry.size;
                }
                loaded += 1;
            }
        }
        Ok(loaded)
    }

    /// Rebinds `id` to `module_name`, removing it from its previous module slot and
    /// inserting into the lowest free slot of `module_name` (`Resources_Bind`).
    pub fn bind_module(
        &mut self,
        id: i32,
        module_name: &str,
    ) -> Result<ModuleResState, ResourceTableError> {
        let (row, slot) = Self::split_id(id)?;
        let old_module = {
            let entry = self.rows[row]
                .as_ref()
                .and_then(|r| r[slot].as_ref())
                .ok_or(ResourceTableError::EntryNotFound(id))?;
            entry.module_name.clone()
        };

        let target_state = if old_module.as_deref() == Some(module_name) {
            // Retail `Resources_Bind` always calls `ResTable_Remove` + `ResTable_Add`,
            // compacting the entry into the lowest free slot (cannot fail after remove).
            let target = self.modules.entry(module_name.to_owned()).or_default();
            target.remove(id);
            target.insert(id, module_name)?;
            target.state
        } else {
            // Allocate in target module first so a full target table leaves state untouched.
            let target = self.modules.entry(module_name.to_owned()).or_default();
            target.insert(id, module_name)?;
            let state = target.state;
            if let Some(prev) = old_module
                && let Some(prev_tbl) = self.modules.get_mut(&prev)
            {
                prev_tbl.remove(id);
            }
            state
        };

        if let Some(entry) = self.rows[row].as_mut().and_then(|r| r[slot].as_mut()) {
            entry.module_name = Some(module_name.to_owned());
        }
        Ok(target_state)
    }

    /// Replaces `data`, clears `live_handle` (`locked`), sets `status = Parked`, and rebinds
    /// to `module_name` (`Resources_SetData` at `src/engine/framework.cpp:3120`).
    pub fn set_data(
        &mut self,
        id: i32,
        module_name: &str,
        data: Vec<u8>,
    ) -> Result<ModuleResState, ResourceTableError> {
        // Bind first so a `ModuleTableFull` error leaves `entry` untouched.
        let state = self.bind_module(id, module_name)?;
        let (row, slot) = Self::split_id(id)?;
        let entry = self.rows[row]
            .as_mut()
            .and_then(|r| r[slot].as_mut())
            .ok_or(ResourceTableError::EntryNotFound(id))?;
        entry.data = data;
        entry.live_handle = 0;
        entry.status = ResourceStatus::Parked;
        Ok(state)
    }

    /// Deletes entry `id` and unlinks it from its module table (`Resources_Delete`).
    /// Returns `Ok(true)` if an entry was removed, `Ok(false)` if the slot was already empty.
    pub fn delete_entry(&mut self, id: i32) -> Result<bool, ResourceTableError> {
        let (row, slot) = Self::split_id(id)?;
        let row_vec = self.rows[row]
            .as_mut()
            .ok_or(ResourceTableError::RowMissing(row))?;
        let Some(removed) = row_vec[slot].take() else {
            return Ok(false);
        };
        if let Some(mod_name) = removed.module_name
            && let Some(tbl) = self.modules.get_mut(&mod_name)
        {
            tbl.remove(id);
        }
        Ok(true)
    }

    /// Returns the resource ID currently in `slot_idx` of `module_name`, if any.
    #[must_use]
    pub fn module_slot_id(&self, module_name: &str, slot_idx: usize) -> Option<i32> {
        self.modules
            .get(module_name)
            .and_then(|m| m.items.get(slot_idx).copied().flatten())
    }

    /// Two-phase non-closure half of [`Self::charge_entry`] for re-entrant hosts
    /// (`ResTable_Charge`): validates budget/lock, transitions `Parked -> Active`,
    /// debits `total_bytes`, and returns `(outcome, size)` so the caller can invoke
    /// `cb2004` with full host borrow access before calling [`Self::finish_charge_entry`].
    pub fn begin_charge_entry(
        &mut self,
        id: i32,
    ) -> Result<(ChargeOutcome, u32), ResourceTableError> {
        let (row, slot) = Self::split_id(id)?;
        let (status, size, locked, mod_state) = {
            let entry = self.rows[row]
                .as_ref()
                .and_then(|r| r[slot].as_ref())
                .ok_or(ResourceTableError::EntryNotFound(id))?;
            let state = entry
                .module_name
                .as_deref()
                .and_then(|m| self.modules.get(m))
                .map_or(ModuleResState::Parked, |m| m.state);
            (entry.status, entry.size, entry.is_locked(), state)
        };

        if mod_state == ModuleResState::Parked || status != ResourceStatus::Parked {
            return Ok((ChargeOutcome::Skipped, size));
        }
        if self.total_bytes < size {
            return Ok((ChargeOutcome::InsufficientBudget, size));
        }
        if locked {
            return Err(ResourceTableError::EntryLocked(id));
        }

        if let Some(entry) = self.rows[row].as_mut().and_then(|r| r[slot].as_mut()) {
            entry.status = ResourceStatus::Active;
        }
        self.total_bytes = self.total_bytes.wrapping_sub(size);
        Ok((ChargeOutcome::Charged, size))
    }

    /// Second half of [`Self::begin_charge_entry`] (`if (e->size > 0) g_resPending++`).
    pub fn finish_charge_entry(&mut self, size: u32) {
        if size != 0 {
            self.pending_count += 1;
        }
    }

    /// Two-phase non-closure half of [`Self::unload_entry`] (`Resource_Load`):
    /// transitions `Active -> Parked`, refunds `total_bytes`, and returns `Some(size)`
    /// when `cb2008` should run followed by [`Self::finish_unload_entry`].
    pub fn begin_unload_entry(&mut self, id: i32) -> Result<Option<u32>, ResourceTableError> {
        let (row, slot) = Self::split_id(id)?;
        let size = {
            let entry = self.rows[row]
                .as_mut()
                .and_then(|r| r[slot].as_mut())
                .ok_or(ResourceTableError::EntryNotFound(id))?;
            if entry.status != ResourceStatus::Active {
                return Ok(None);
            }
            entry.status = ResourceStatus::Parked;
            entry.size
        };
        self.total_bytes = self.total_bytes.saturating_add(size);
        Ok(Some(size))
    }

    /// Second half of [`Self::begin_unload_entry`] (`if (e->size) g_resPending--`).
    pub fn finish_unload_entry(&mut self, size: u32) {
        if size != 0 {
            self.pending_count -= 1;
        }
    }

    /// Charges a parked entry in an active module against `total_bytes` (`ResTable_Charge`).
    pub fn charge_entry<F>(
        &mut self,
        id: i32,
        mut on_create: F,
    ) -> Result<ChargeOutcome, ResourceTableError>
    where
        F: FnMut(&mut Self, i32, bool),
    {
        let (outcome, size) = self.begin_charge_entry(id)?;
        match outcome {
            ChargeOutcome::Skipped => Ok(ChargeOutcome::Skipped),
            ChargeOutcome::InsufficientBudget => {
                on_create(self, id, false);
                Ok(ChargeOutcome::InsufficientBudget)
            }
            ChargeOutcome::Charged => {
                on_create(self, id, true);
                self.finish_charge_entry(size);
                Ok(ChargeOutcome::Charged)
            }
        }
    }

    /// Unloads an active entry back to `Parked` and refunds `total_bytes` (`Resource_Load`).
    pub fn unload_entry<F>(&mut self, id: i32, mut on_unload: F) -> Result<bool, ResourceTableError>
    where
        F: FnMut(&mut Self, i32),
    {
        let Some(size) = self.begin_unload_entry(id)? else {
            return Ok(false);
        };
        on_unload(self, id);
        self.finish_unload_entry(size);
        Ok(true)
    }

    /// Transitions a module `Parked -> ActiveInScene` and charges all non-flagged entries
    /// scanning live module slots `0..1000` (`ResTable_Unload` at `src/engine/framework.cpp:615`).
    pub fn activate_module<F>(
        &mut self,
        module_name: &str,
        mut on_create: F,
    ) -> Result<usize, ResourceTableError>
    where
        F: FnMut(&mut Self, i32, bool),
    {
        {
            let Some(tbl) = self.modules.get_mut(module_name) else {
                return Ok(0);
            };
            if tbl.state != ModuleResState::Parked {
                return Ok(0);
            }
            tbl.state = ModuleResState::ActiveInScene;
        }

        let mut charged = 0usize;
        for slot_idx in 0..MAX_MODULE_ITEMS {
            let Some(id) = self
                .modules
                .get(module_name)
                .and_then(|m| m.items.get(slot_idx).copied().flatten())
            else {
                continue;
            };
            if self.get(id).is_none_or(|e| (e.flags & 1) != 0) {
                continue;
            }
            if matches!(
                self.charge_entry(id, &mut on_create)?,
                ChargeOutcome::Charged
            ) {
                charged += 1;
            }
        }
        Ok(charged)
    }

    /// Transitions a module `ActiveInScene -> Parked` and unloads all active entries
    /// scanning live module slots `0..1000` (`ResTable_Load` at `src/engine/framework.cpp:633`).
    pub fn deactivate_module<F>(
        &mut self,
        module_name: &str,
        mut on_unload: F,
    ) -> Result<usize, ResourceTableError>
    where
        F: FnMut(&mut Self, i32),
    {
        if self.module_state(module_name) != Some(ModuleResState::ActiveInScene) {
            return Ok(0);
        }

        let mut unloaded = 0usize;
        for slot_idx in 0..MAX_MODULE_ITEMS {
            let Some(id) = self
                .modules
                .get(module_name)
                .and_then(|m| m.items.get(slot_idx).copied().flatten())
            else {
                continue;
            };
            if self.get(id).is_some() && self.unload_entry(id, &mut on_unload)? {
                unloaded += 1;
            }
        }
        if let Some(tbl) = self.modules.get_mut(module_name) {
            tbl.state = ModuleResState::Parked;
        }
        Ok(unloaded)
    }

    /// Returns the number of live entries across all rows.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.rows
            .iter()
            .flatten()
            .flat_map(|row| row.iter())
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Iterates over all entries in deterministic `(row, slot)` order.
    pub fn iter_entries(&self) -> impl Iterator<Item = &ResourceEntry> {
        self.rows
            .iter()
            .flatten()
            .flat_map(|row| row.iter())
            .flatten()
    }

    /// Mutably iterates over all entries in deterministic `(row, slot)` order.
    pub fn iter_entries_mut(&mut self) -> impl Iterator<Item = &mut ResourceEntry> {
        self.rows
            .iter_mut()
            .flatten()
            .flat_map(|row| row.iter_mut())
            .flatten()
    }

    /// Encodes this resource table into the exact retail `.pl1` `anm` binary format
    /// (`Resources_Save` + `Resource_Write` at `src/engine/framework.cpp:3243, 547`).
    #[must_use]
    pub fn encode_anm(&self) -> Vec<u8> {
        let mut w = LeWriter::new();
        for row_opt in &self.rows {
            match row_opt {
                None => {
                    w.write_i32(0);
                }
                Some(slots) => {
                    w.write_i32(1);
                    for entry_opt in slots {
                        match entry_opt {
                            None => w.write_i32(-1),
                            Some(entry) => {
                                w.write_i32(entry.id);
                                let mod_name = entry.module_name.as_deref().unwrap_or("");
                                let mut cp = encode_cp1251(mod_name);
                                cp.push(0);
                                w.write_u32(cp.len() as u32);
                                w.write_bytes(&cp);

                                w.write_u32(entry.data.len() as u32);
                                if entry.data.len() == VEHICLE_RES_DESC_WIRE_SIZE {
                                    w.write_bytes(&entry.data[..296]);
                                    w.write_bytes(&[0u8; 4]);
                                } else {
                                    w.write_bytes(&entry.data);
                                }
                            }
                        }
                    }
                }
            }
            w.write_i32(-2);
        }
        w.into_vec()
    }

    /// Decodes a retail `.pl1` `anm` binary stream into a fresh [`WorldResourceTable`],
    /// allocating every row marked present (`first != 0`).
    pub fn decode_anm(bytes: &[u8]) -> Result<Self, ResourceTableError> {
        let mut table = Self::new();
        table.decode_anm_into(bytes, true)?;
        Ok(table)
    }

    /// Decodes a retail `.pl1` `anm` binary stream into `self`
    /// (`Resources_Read` + `Resource_Read` at `src/engine/framework.cpp:1051, 522`).
    ///
    /// Parses and validates the entire stream before mutating `self` so malformed
    /// streams never leave the table half-populated. When `create_missing_rows`
    /// is `true`, rows with `first != 0` are allocated automatically; when `false`,
    /// entries targeting unallocated rows are skipped (matching retail `Resources_Read`
    /// after `Game_StartWorld` pre-allocates rows).
    pub fn decode_anm_into(
        &mut self,
        bytes: &[u8],
        create_missing_rows: bool,
    ) -> Result<usize, ResourceTableError> {
        let mut r = LeReader::new(bytes);
        let mut present_rows = Vec::new();
        let mut staged: Vec<(i32, String, Vec<u8>)> = Vec::new();
        let mut seen_ids = std::collections::BTreeSet::new();

        for row_idx in 0..MAX_RESOURCE_ROWS {
            let first = r.read_i32()?;
            let mut token = r.read_i32()?;
            if first == 0 {
                if token != -2 {
                    return Err(ResourceTableError::InvalidAnm(
                        "absent row missing -2 terminator",
                    ));
                }
                continue;
            }
            present_rows.push(row_idx);

            let mut slot_reads = 0usize;
            while token != -2 {
                if slot_reads >= MAX_RESOURCE_SLOTS {
                    return Err(ResourceTableError::InvalidAnm(
                        "row exceeded 500 slot records before -2 terminator",
                    ));
                }
                slot_reads += 1;

                if token >= 0 {
                    let id = token;
                    let (entry_row, _entry_slot) = Self::split_id(id)?;
                    if entry_row != row_idx {
                        return Err(ResourceTableError::InvalidAnm("entry id row mismatch"));
                    }
                    if !seen_ids.insert(id) {
                        return Err(ResourceTableError::InvalidAnm("duplicate entry id in anm"));
                    }

                    let name_len = r.read_u32()? as usize;
                    if name_len == 0 || name_len > MAX_ANM_MODULE_NAME_BYTES {
                        return Err(ResourceTableError::InvalidAnm(
                            "entry module name length out of bounds",
                        ));
                    }
                    let name_raw = r.read_bytes(name_len)?;
                    let trimmed = match name_raw.iter().position(|&b| b == 0) {
                        Some(nul) => &name_raw[..nul],
                        None => name_raw,
                    };
                    let module_name = decode_cp1251(trimmed);

                    let data_size = r.read_u32()? as usize;
                    if data_size > MAX_ANM_ENTRY_DATA_BYTES {
                        return Err(ResourceTableError::InvalidAnm(
                            "entry data size exceeds safety limit",
                        ));
                    }
                    let mut data = r.read_bytes(data_size)?.to_vec();
                    // Normalize dead 32-bit pointer tail in retail VehicleResDesc300 records
                    // (overwritten on load and zeroed on 64-bit save by `Resource_Read`/`Resource_Write`).
                    if data.len() == VEHICLE_RES_DESC_WIRE_SIZE {
                        data[296..300].fill(0);
                    }
                    staged.push((id, module_name, data));
                } else if token != -1 {
                    return Err(ResourceTableError::InvalidAnm(
                        "unexpected negative token in row",
                    ));
                }
                token = r.read_i32()?;
            }
        }

        if !r.is_empty() {
            return Err(ResourceTableError::InvalidAnm(
                "trailing bytes after 400 rows",
            ));
        }

        if create_missing_rows {
            for row_idx in present_rows {
                self.ensure_row(row_idx)?;
            }
        }

        let mut loaded = 0usize;
        for (id, module_name, data) in staged {
            let (entry_row, _) = Self::split_id(id)?;
            if self.has_row(entry_row) {
                if self.get(id).is_none() {
                    self.create_entry(id, &module_name)?;
                }
                self.set_data(id, &module_name, data)?;
                loaded += 1;
            }
        }
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_budget_rehome_and_guards_match_framework_cpp() {
        let mut tbl = WorldResourceTable::with_budget(1000);
        assert!(tbl.ensure_row(100).unwrap());
        assert!(!tbl.ensure_row(100).unwrap());
        assert!(matches!(
            tbl.ensure_row(400),
            Err(ResourceTableError::RowOutOfRange(400))
        ));

        assert_eq!(
            tbl.create_entry(100_005, "ap").unwrap(),
            ResourceStatus::Uninit
        );
        assert!(matches!(
            tbl.create_entry(100_005, "ap"),
            Err(ResourceTableError::EntryAlreadyExists(100_005))
        ));
        assert!(matches!(
            tbl.create_entry(101_000, "ap"),
            Err(ResourceTableError::RowMissing(101))
        ));

        let payload = vec![0xAA; 16];
        assert_eq!(
            tbl.set_data(100_005, "ap", payload.clone()).unwrap(),
            ModuleResState::Parked
        );
        tbl.get_mut(100_005).unwrap().size = 600;

        // Add a second entry exceeding remaining budget and a flagged entry.
        tbl.create_entry(100_006, "ap").unwrap();
        tbl.set_data(100_006, "ap", vec![1, 2, 3]).unwrap();
        tbl.get_mut(100_006).unwrap().size = 500;

        tbl.create_entry(100_007, "ap").unwrap();
        tbl.set_data(100_007, "ap", vec![9]).unwrap();
        tbl.get_mut(100_007).unwrap().size = 100;
        tbl.get_mut(100_007).unwrap().flags = 1; // skipped by activate_module

        let mut events = Vec::new();
        let charged = tbl
            .activate_module("ap", |_t, id, create| events.push((id, create)))
            .unwrap();
        assert_eq!(charged, 1);
        assert_eq!(events, vec![(100_005, true), (100_006, false)]);
        assert_eq!(tbl.total_bytes, 400);
        assert_eq!(tbl.pending_count, 1);
        assert_eq!(tbl.get(100_005).unwrap().status, ResourceStatus::Active);
        assert_eq!(tbl.get(100_006).unwrap().status, ResourceStatus::Parked);
        assert_eq!(tbl.module_state("ap"), Some(ModuleResState::ActiveInScene));

        // Locked entry (`live_handle != 0`) fails cleanly on charge; `set_data` clears `live_handle`.
        tbl.total_bytes = 2000;
        tbl.get_mut(100_006).unwrap().live_handle = 42;
        assert!(tbl.get(100_006).unwrap().is_locked());
        assert!(matches!(
            tbl.charge_entry(100_006, |_, _, _| {}),
            Err(ResourceTableError::EntryLocked(100_006))
        ));
        tbl.set_data(100_006, "ap", vec![4, 5]).unwrap();
        assert!(!tbl.get(100_006).unwrap().is_locked());

        // Deactivate scans live slots: moving 100_006 out to another active module during 100_005's
        // unload callback prevents 100_006 from being wrongly unloaded.
        tbl.set_module_state("aa", ModuleResState::ActiveInScene);
        tbl.charge_entry(100_006, |_, _, _| {}).unwrap();
        let mut unloaded_ids = Vec::new();
        let unloaded = tbl
            .deactivate_module("ap", |t, id| {
                unloaded_ids.push(id);
                if id == 100_005 {
                    t.bind_module(100_006, "aa").unwrap();
                }
            })
            .unwrap();
        assert_eq!(unloaded, 1);
        assert_eq!(unloaded_ids, vec![100_005]);
        assert_eq!(tbl.get(100_005).unwrap().status, ResourceStatus::Parked);
        assert_eq!(tbl.get(100_006).unwrap().status, ResourceStatus::Active);
        assert_eq!(tbl.module_state("ap"), Some(ModuleResState::Parked));

        // Same-module rebind compacts entry into lowest free slot (`Resources_Bind` parity).
        tbl.delete_entry(100_005).unwrap(); // frees slot 0 in "ap"
        tbl.bind_module(100_007, "ap").unwrap();
        assert_eq!(tbl.modules.get("ap").unwrap().item_ids(), vec![100_007]);

        // Rehome and delete.
        tbl.bind_module(100_007, "aa").unwrap();
        assert_eq!(tbl.get(100_007).unwrap().module_name.as_deref(), Some("aa"));
        assert!(tbl.delete_entry(100_007).unwrap());
        assert!(!tbl.delete_entry(100_007).unwrap());
        assert!(tbl.get(100_007).is_none());
    }

    #[test]
    fn anm_round_trip_zeroes_vehicle_300_tail_and_rejects_malformed() {
        let mut tbl = WorldResourceTable::new();
        tbl.ensure_row(100).unwrap();
        tbl.ensure_row(1).unwrap();

        tbl.create_entry(100_000, "ap").unwrap();
        let mut desc300 = vec![0x33u8; VEHICLE_RES_DESC_WIRE_SIZE];
        desc300[296..300].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        tbl.set_data(100_000, "ap", desc300).unwrap();

        tbl.create_entry(1_002, "мод").unwrap();
        tbl.set_data(1_002, "мод", vec![1, 2, 3, 4, 5]).unwrap();

        let encoded = tbl.encode_anm();
        let decoded = WorldResourceTable::decode_anm(&encoded).unwrap();
        assert_eq!(decoded.entry_count(), 2);
        assert!(decoded.has_row(100));
        assert!(decoded.has_row(1));
        assert!(!decoded.has_row(2));

        let e0 = decoded.get(100_000).unwrap();
        assert_eq!(e0.module_name.as_deref(), Some("ap"));
        assert_eq!(e0.data.len(), 300);
        assert_eq!(&e0.data[..296], &[0x33u8; 296]);
        assert_eq!(&e0.data[296..300], &[0, 0, 0, 0]);

        let e1 = decoded.get(1_002).unwrap();
        assert_eq!(e1.module_name.as_deref(), Some("мод"));
        assert_eq!(e1.data, vec![1, 2, 3, 4, 5]);

        // Re-encoding decoded table is byte-identical.
        assert_eq!(decoded.encode_anm(), encoded);

        // `decode_anm_into(..., false)` only loads entries whose rows are pre-allocated.
        let mut partial = WorldResourceTable::new();
        partial.ensure_row(100).unwrap();
        let loaded = partial.decode_anm_into(&encoded, false).unwrap();
        assert_eq!(loaded, 1);
        assert!(partial.get(100_000).is_some());
        assert!(partial.get(1_002).is_none());

        // Truncated & trailing bytes leave target table untouched (atomic staging).
        let before = partial.clone();
        assert!(
            partial
                .decode_anm_into(&encoded[..encoded.len() - 4], true)
                .is_err()
        );
        assert_eq!(partial, before);
        let mut extra = encoded.clone();
        extra.push(0);
        assert!(matches!(
            partial.decode_anm_into(&extra, true),
            Err(ResourceTableError::InvalidAnm(_))
        ));
        assert_eq!(partial, before);

        // Mismatched row ID inside row 0 is rejected cleanly.
        let mut bad_row = LeWriter::new();
        bad_row.write_i32(1); // row 0 present
        bad_row.write_i32(200_005); // wrong row!
        bad_row.write_i32(-2);
        for _ in 1..MAX_RESOURCE_ROWS {
            bad_row.write_i32(0);
            bad_row.write_i32(-2);
        }
        assert!(matches!(
            WorldResourceTable::decode_anm(bad_row.as_slice()),
            Err(ResourceTableError::InvalidAnm("entry id row mismatch"))
        ));
    }
}
