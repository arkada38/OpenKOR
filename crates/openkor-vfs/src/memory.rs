use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::{Vfs, VfsDirEntry, VfsError, VfsMetadata, normalize_separators};

#[derive(Debug, Clone)]
struct MemFile {
    canonical_path: String,
    data: Vec<u8>,
    mtime_nanos: i128,
}

#[derive(Debug, Default)]
struct MemoryInner {
    next_tick: i128,
    /// `ascii_lower_path -> canonical_dir_path` (no leading/trailing slashes; `""` = root)
    dirs: BTreeMap<String, String>,
    /// `ascii_lower_path -> MemFile`
    files: BTreeMap<String, MemFile>,
}

/// Deterministic, thread-safe, in-memory case-insensitive [`Vfs`] backend for
/// headless unit tests.
#[derive(Debug, Default)]
pub struct MemoryVfs {
    inner: Mutex<MemoryInner>,
}

impl MemoryVfs {
    #[must_use]
    pub fn new() -> Self {
        let mut inner = MemoryInner::default();
        inner.dirs.insert(String::new(), String::new());
        Self {
            inner: Mutex::new(inner),
        }
    }

    fn clean_rel(path: &str) -> Result<Vec<String>, VfsError> {
        let norm = normalize_separators(path);
        let trimmed = norm.trim_start_matches('/');
        let mut parts = Vec::new();
        for comp in trimmed.split('/') {
            if comp.is_empty() || comp == "." {
                continue;
            }
            if comp == ".." {
                if parts.pop().is_none() {
                    return Err(VfsError::InvalidPath(path.to_string()));
                }
            } else {
                parts.push(comp.to_string());
            }
        }
        Ok(parts)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, MemoryInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn resolve_parent_canonical(inner: &MemoryInner, parts: &[String]) -> Option<String> {
        if parts.is_empty() {
            return Some(String::new());
        }
        let lower = parts
            .iter()
            .map(|p| p.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("/");
        inner.dirs.get(&lower).cloned()
    }
}

impl Vfs for MemoryVfs {
    fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
        let parts = Self::clean_rel(path)?;
        let key = parts
            .iter()
            .map(|p| p.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("/");
        let inner = self.lock();
        inner
            .files
            .get(&key)
            .map(|f| f.data.clone())
            .ok_or_else(|| VfsError::NotFound(path.to_string()))
    }

    fn write(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        let parts = Self::clean_rel(path)?;
        let Some((leaf, parent_parts)) = parts.split_last() else {
            return Err(VfsError::InvalidPath(path.to_string()));
        };
        let mut inner = self.lock();
        let parent_canonical = Self::resolve_parent_canonical(&inner, parent_parts)
            .ok_or_else(|| VfsError::NotFound(path.to_string()))?;

        let key = parts
            .iter()
            .map(|p| p.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("/");
        if inner.dirs.contains_key(&key) {
            return Err(VfsError::InvalidPath(path.to_string()));
        }

        inner.next_tick += 1;
        let tick = inner.next_tick;
        let canonical = if let Some(existing) = inner.files.get(&key) {
            existing.canonical_path.clone()
        } else if parent_canonical.is_empty() {
            leaf.clone()
        } else {
            format!("{parent_canonical}/{leaf}")
        };
        inner.files.insert(
            key,
            MemFile {
                canonical_path: canonical,
                data: data.to_vec(),
                mtime_nanos: tick,
            },
        );
        Ok(())
    }

    fn write_atomic(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        self.write(path, data)
    }

    fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
        let parts = Self::clean_rel(path)?;
        let key = parts
            .iter()
            .map(|p| p.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("/");
        let inner = self.lock();
        if let Some(file) = inner.files.get(&key) {
            return Ok(VfsMetadata {
                size: file.data.len() as u64,
                mtime_nanos: file.mtime_nanos,
                is_dir: false,
            });
        }
        if inner.dirs.contains_key(&key) {
            return Ok(VfsMetadata {
                size: 0,
                mtime_nanos: 0,
                is_dir: true,
            });
        }
        Err(VfsError::NotFound(path.to_string()))
    }

    fn list_dir(&self, dir: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
        let parts = Self::clean_rel(dir)?;
        let dir_key = parts
            .iter()
            .map(|p| p.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("/");
        let inner = self.lock();
        if !inner.dirs.contains_key(&dir_key) {
            return Err(VfsError::NotFound(dir.to_string()));
        }

        let mut entries = Vec::new();
        for (k, canon) in &inner.dirs {
            if k.is_empty() || k == &dir_key {
                continue;
            }
            let parent = match k.rsplit_once('/') {
                Some((p, _)) => p,
                None => "",
            };
            if parent == dir_key {
                let name = canon.rsplit('/').next().unwrap_or(canon).to_string();
                entries.push(VfsDirEntry { name, is_dir: true });
            }
        }
        for (k, file) in &inner.files {
            let parent = match k.rsplit_once('/') {
                Some((p, _)) => p,
                None => "",
            };
            if parent == dir_key {
                let name = file
                    .canonical_path
                    .rsplit('/')
                    .next()
                    .unwrap_or(&file.canonical_path)
                    .to_string();
                entries.push(VfsDirEntry {
                    name,
                    is_dir: false,
                });
            }
        }
        entries.sort();
        Ok(entries)
    }

    fn create_dir_all(&self, path: &str) -> Result<(), VfsError> {
        let parts = Self::clean_rel(path)?;
        let mut inner = self.lock();
        let mut cur_lower = String::new();
        let mut cur_canon = String::new();
        for comp in parts {
            let lower = comp.to_ascii_lowercase();
            let next_lower = if cur_lower.is_empty() {
                lower
            } else {
                format!("{cur_lower}/{lower}")
            };
            if inner.files.contains_key(&next_lower) {
                return Err(VfsError::InvalidPath(path.to_string()));
            }
            let next_canon = if let Some(existing) = inner.dirs.get(&next_lower) {
                existing.clone()
            } else {
                let created = if cur_canon.is_empty() {
                    comp
                } else {
                    format!("{cur_canon}/{comp}")
                };
                inner.dirs.insert(next_lower.clone(), created.clone());
                created
            };
            cur_lower = next_lower;
            cur_canon = next_canon;
        }
        Ok(())
    }

    fn remove_file(&self, path: &str) -> Result<(), VfsError> {
        let parts = Self::clean_rel(path)?;
        let key = parts
            .iter()
            .map(|p| p.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("/");
        let mut inner = self.lock();
        if inner.files.remove(&key).is_some() {
            Ok(())
        } else {
            Err(VfsError::NotFound(path.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_vfs_case_insensitive_lookup_overwrite_and_sorted_listing() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all(r".\COMMON\SubDir").unwrap();
        vfs.write("COMMON/Common1.ovl", b"alpha").unwrap();
        vfs.write("TRUCK.INI", b"[General]\r\n").unwrap();

        assert_eq!(vfs.read(r".\common\common1.ovl").unwrap(), b"alpha");
        let st1 = vfs.stat("truck.ini").unwrap();
        assert_eq!(st1.size, 11);
        assert!(!st1.is_dir);

        // Overwrite with different case preserves original canonical name and advances mtime.
        vfs.write_atomic("truck.ini", b"[General]\r\nk=1\r\n")
            .unwrap();
        let st2 = vfs.stat("TRUCK.INI").unwrap();
        assert!(st2.mtime_nanos > st1.mtime_nanos);

        let root_entries = vfs.list_dir(".").unwrap();
        assert_eq!(
            root_entries,
            vec![
                VfsDirEntry {
                    name: "COMMON".to_string(),
                    is_dir: true,
                },
                VfsDirEntry {
                    name: "TRUCK.INI".to_string(),
                    is_dir: false,
                },
            ]
        );

        vfs.remove_file("truck.ini").unwrap();
        assert!(vfs.read("TRUCK.INI").is_err());
    }
}
