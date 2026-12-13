use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use crate::{Vfs, VfsDirEntry, VfsError, VfsMetadata, normalize_separators};

static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Host OS filesystem [`Vfs`] backend with case-insensitive component
/// resolution, deterministic `BTreeMap` directory caching, and atomic sibling
/// temp-file writes.
#[derive(Debug, Default)]
pub struct HostFs {
    root: Option<PathBuf>,
    /// `cache_dir_key -> (ascii_lower_entry -> actual_entry_name)`
    dir_cache: Mutex<BTreeMap<String, BTreeMap<String, String>>>,
}

impl HostFs {
    /// Creates a `HostFs` resolving relative paths against the current working
    /// directory (matching transitional C++ host conventions).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `HostFs` anchored at `root` for relative paths.
    #[must_use]
    pub fn with_root(root: impl Into<PathBuf>) -> Self {
        Self {
            root: Some(root.into()),
            dir_cache: Mutex::new(BTreeMap::new()),
        }
    }

    /// Invalidates cached directory listings for `path_or_dir` and its parent
    /// (or clears the entire cache when `path_or_dir` is empty).
    pub fn invalidate_cache(&self, path_or_dir: &str) {
        let mut cache = self
            .dir_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if path_or_dir.is_empty() {
            cache.clear();
            return;
        }
        let norm = normalize_separators(path_or_dir);
        cache.remove(&Self::cache_key_for_dir(&norm));
        if let Some((parent, _)) = norm.rsplit_once('/') {
            let parent_key = if parent.is_empty() {
                "/".to_string()
            } else if parent.len() == 2 && parent.as_bytes()[1] == b':' {
                format!("{parent}/")
            } else {
                parent.to_string()
            };
            cache.remove(&Self::cache_key_for_dir(&parent_key));
        } else {
            cache.remove(".");
        }
    }

    /// Resolves `path` component-by-component case-insensitively on all OSes.
    ///
    /// When `for_write` is `true` and an existing entry matches the leaf
    /// component case-insensitively, the existing entry's exact case is
    /// preserved so overwrites update the file in place on case-sensitive
    /// filesystems (Linux `ext4`, APFS case-sensitive).
    pub fn resolve_path(&self, path: &str, for_write: bool) -> Result<String, VfsError> {
        if path.is_empty() {
            return Err(VfsError::InvalidPath(String::new()));
        }
        let norm_input = normalize_separators(path);
        let confined_rel = if self.root.is_some() {
            Some(Self::confine_relative(path, &norm_input)?)
        } else {
            None
        };
        let effective_input = confined_rel.as_deref().unwrap_or(norm_input.as_str());
        let combined = self.apply_root(effective_input);
        let norm = normalize_separators(&combined);
        if norm.is_empty() {
            return Ok(".".to_string());
        }
        // Fast path for read-only lookups whose exact case already exists on disk
        // (avoids directory scans and stays coherent with external file writes).
        if !for_write && Path::new(&norm).exists() {
            return Ok(norm);
        }

        // Anchor relative paths directly at `self.root` so case-insensitive resolution never
        // scans unreadable ancestor directories (e.g. Android `/data`, `/data/user`, `/data/user/0`).
        let (mut cur, rest) = if let Some(root) = &self.root {
            let root_str = normalize_separators(&root.to_string_lossy());
            let rel = confined_rel.as_deref().unwrap_or("");
            if root_str.is_empty() || root_str == "." {
                (String::new(), rel)
            } else {
                (root_str, rel)
            }
        } else {
            Self::split_root(&norm)
        };
        let parts: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();

        for (i, &comp) in parts.iter().enumerate() {
            if comp == "." {
                if cur.is_empty() {
                    cur.push('.');
                }
                continue;
            }
            if comp == ".." {
                Self::append_comp(&mut cur, comp);
                continue;
            }
            let dir_to_scan = if cur.is_empty() { "." } else { cur.as_str() };
            if let Some(actual) = self.lookup_cached_entry(dir_to_scan, &comp.to_ascii_lowercase())
            {
                Self::append_comp(&mut cur, &actual);
            } else {
                Self::append_comp(&mut cur, comp);
                // If `dir_to_scan` is traversable (+x) but unreadable (-r), `cur` may still exist
                // on disk; keep resolving subsequent components case-insensitively.
                if i + 1 < parts.len() && Path::new(&cur).exists() {
                    continue;
                }
                if !for_write || i + 1 < parts.len() {
                    for &tail in &parts[i + 1..] {
                        Self::append_comp(&mut cur, tail);
                    }
                    break;
                }
            }
        }

        if cur.is_empty() {
            cur.push('.');
        }
        Ok(cur)
    }

    fn confine_relative(raw_path: &str, norm_input: &str) -> Result<String, VfsError> {
        if Self::is_abs_path(norm_input) {
            return Err(VfsError::InvalidPath(raw_path.to_owned()));
        }
        let mut stack: Vec<&str> = Vec::new();
        for comp in norm_input.split('/') {
            match comp {
                "" | "." => {}
                ".." => {
                    if stack.pop().is_none() {
                        return Err(VfsError::InvalidPath(raw_path.to_owned()));
                    }
                }
                other => stack.push(other),
            }
        }
        if stack.is_empty() {
            Ok(".".to_string())
        } else {
            Ok(stack.join("/"))
        }
    }

    fn is_abs_path(norm: &str) -> bool {
        norm.starts_with('/')
            || (norm.len() >= 2
                && norm.as_bytes()[0].is_ascii_alphabetic()
                && norm.as_bytes()[1] == b':')
    }

    fn apply_root(&self, path: &str) -> String {
        let norm = normalize_separators(path);
        let Some(root) = &self.root else {
            return norm;
        };
        if Self::is_abs_path(&norm) {
            return norm;
        }
        let root_str = normalize_separators(&root.to_string_lossy());
        if root_str.is_empty() || root_str == "." {
            norm
        } else if norm.is_empty() || norm == "." {
            root_str
        } else {
            format!("{root_str}/{norm}")
        }
    }

    fn split_root(norm: &str) -> (String, &str) {
        let b = norm.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            if b.len() >= 3 && b[2] == b'/' {
                return (norm[..3].to_string(), &norm[3..]);
            }
            return (norm[..2].to_string(), &norm[2..]);
        }
        if let Some(after_unc) = norm.strip_prefix("//") {
            if let Some(s1) = after_unc.find('/') {
                let after_server = 2 + s1 + 1;
                if let Some(s2) = norm[after_server..].find('/') {
                    let end = after_server + s2 + 1;
                    return (norm[..end].to_string(), &norm[end..]);
                }
                return (norm.to_string(), "");
            }
            return (norm.to_string(), "");
        }
        if let Some(rest) = norm.strip_prefix('/') {
            return ("/".to_string(), rest);
        }
        (String::new(), norm)
    }

    fn append_comp(base: &mut String, comp: &str) {
        if !base.is_empty() && !base.ends_with('/') && !base.ends_with(':') {
            base.push('/');
        }
        base.push_str(comp);
    }

    fn cache_key_for_dir(dir: &str) -> String {
        if dir.is_empty() {
            ".".to_string()
        } else {
            dir.to_string()
        }
    }

    fn read_dir_map(dir: &str) -> Option<BTreeMap<String, String>> {
        let rd = fs::read_dir(dir).ok()?;
        let mut map = BTreeMap::new();
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let lower = name.to_ascii_lowercase();
            map.entry(lower).or_insert(name);
        }
        Some(map)
    }

    fn lookup_cached_entry(&self, dir: &str, lower_name: &str) -> Option<String> {
        let key = Self::cache_key_for_dir(dir);
        let mut cache = self
            .dir_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(found) = cache.get(&key).and_then(|m| m.get(lower_name)).cloned() {
            return Some(found);
        }
        // Refresh from disk on cache miss so files created outside HostFs (e.g. legacy C++)
        // are observed immediately on case-sensitive filesystems.
        let map = Self::read_dir_map(&key)?;
        let found = map.get(lower_name).cloned();
        cache.insert(key, map);
        found
    }

    fn mtime_nanos(meta: &fs::Metadata) -> i128 {
        let Ok(modified) = meta.modified() else {
            return 0;
        };
        match modified.duration_since(UNIX_EPOCH) {
            Ok(d) => i128::try_from(d.as_nanos()).unwrap_or(i128::MAX),
            Err(e) => -i128::try_from(e.duration().as_nanos()).unwrap_or(i128::MAX),
        }
    }

    fn replace_file(tmp: &Path, dst: &Path) -> std::io::Result<()> {
        // Rust's std::fs::rename uses atomic rename(2) on POSIX and
        // MoveFileExW(MOVEFILE_REPLACE_EXISTING) on Windows, avoiding any
        // destructive remove-then-rename data-loss window.
        fs::rename(tmp, dst)
    }
}

impl Vfs for HostFs {
    fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
        let resolved = self.resolve_path(path, false)?;
        match fs::read(&resolved) {
            Ok(bytes) => Ok(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(VfsError::NotFound(resolved)),
            Err(e) => Err(VfsError::Io(e)),
        }
    }

    fn open_read(&self, path: &str) -> Result<Box<dyn crate::VfsReadSeek>, VfsError> {
        let resolved = self.resolve_path(path, false)?;
        match File::open(&resolved) {
            Ok(file) => Ok(Box::new(file)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(VfsError::NotFound(resolved)),
            Err(e) => Err(VfsError::Io(e)),
        }
    }

    fn write(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        let resolved = self.resolve_path(path, true)?;
        fs::write(&resolved, data)?;
        self.invalidate_cache(&resolved);
        Ok(())
    }

    fn write_atomic(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        let resolved = self.resolve_path(path, true)?;
        let dst = Path::new(&resolved);
        let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut tmp_os = OsString::from(&resolved);
        tmp_os.push(format!(".openkor_tmp.{}.{seq}", std::process::id()));
        let tmp = PathBuf::from(tmp_os);

        let mut f = File::create(&tmp)?;
        if let Err(e) = f.write_all(data).and_then(|()| f.sync_data()) {
            drop(f);
            let _ = fs::remove_file(&tmp);
            return Err(VfsError::Io(e));
        }
        drop(f);
        if let Err(e) = Self::replace_file(&tmp, dst) {
            let _ = fs::remove_file(&tmp);
            return Err(VfsError::Io(e));
        }
        self.invalidate_cache(&resolved);
        Ok(())
    }

    fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
        let resolved = self.resolve_path(path, false)?;
        match fs::metadata(&resolved) {
            Ok(meta) => Ok(VfsMetadata {
                size: meta.len(),
                mtime_nanos: Self::mtime_nanos(&meta),
                is_dir: meta.is_dir(),
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(VfsError::NotFound(resolved)),
            Err(e) => Err(VfsError::Io(e)),
        }
    }

    fn list_dir(&self, dir: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
        let dir = if dir.is_empty() { "." } else { dir };
        let resolved = self.resolve_path(dir, false)?;
        let rd = match fs::read_dir(&resolved) {
            Ok(rd) => rd,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(VfsError::NotFound(resolved));
            }
            Err(e) => return Err(VfsError::Io(e)),
        };
        let mut out = Vec::new();
        for entry in rd {
            let entry = entry?;
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            let name = entry.file_name().to_string_lossy().into_owned();
            out.push(VfsDirEntry { name, is_dir });
        }
        out.sort();
        Ok(out)
    }

    fn create_dir_all(&self, path: &str) -> Result<(), VfsError> {
        let resolved = self.resolve_path(path, true)?;
        fs::create_dir_all(&resolved)?;
        self.invalidate_cache(&resolved);
        Ok(())
    }

    fn remove_file(&self, path: &str) -> Result<(), VfsError> {
        let resolved = self.resolve_path(path, false)?;
        match fs::remove_file(&resolved) {
            Ok(()) => {
                self.invalidate_cache(&resolved);
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(VfsError::NotFound(resolved)),
            Err(e) => Err(VfsError::Io(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("openkor_vfs_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn host_fs_case_insensitive_resolve_atomic_write_and_cache_invalidation() {
        let root = unique_temp_dir("host_basic");
        let vfs = HostFs::with_root(&root);

        vfs.create_dir_all(r"SubDir\Nested").unwrap();
        vfs.write_atomic("SubDir/Nested/MixedFile.Dat", b"v1")
            .unwrap();

        // Mixed-case lookup succeeds and sees updated file.
        assert_eq!(vfs.read(r"subdir\nested\mixedfile.dat").unwrap(), b"v1");

        // Bare leaf file directly inside root (no slash in relative path).
        vfs.write_atomic("TRUCK.INI", b"orig").unwrap();
        assert_eq!(vfs.read("truck.ini").unwrap(), b"orig");

        // Overwriting via lowercase updates existing uppercase entry in place with no temp residue.
        vfs.write_atomic("truck.ini", b"updated_content").unwrap();
        assert_eq!(vfs.read("TRUCK.INI").unwrap(), b"updated_content");

        let entries = vfs.list_dir(".").unwrap();
        assert_eq!(vfs.list_dir("").unwrap(), entries);
        assert_eq!(
            entries,
            vec![
                VfsDirEntry {
                    name: "SubDir".to_string(),
                    is_dir: true,
                },
                VfsDirEntry {
                    name: "TRUCK.INI".to_string(),
                    is_dir: false,
                },
            ]
        );

        let st = vfs.stat("truck.ini").unwrap();
        assert_eq!(st.size, 15);
        assert!(!st.is_dir);
        assert_ne!(st.mtime_nanos, 0);

        vfs.remove_file("truck.ini").unwrap();
        assert!(vfs.read("TRUCK.INI").is_err());

        // File created externally after directory cache population must be seen on cache-miss refresh.
        assert!(vfs.read("external_leaf.dat").is_err());
        fs::write(root.join("External_Leaf.DAT"), b"external").unwrap();
        assert_eq!(vfs.read("external_leaf.dat").unwrap(), b"external");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn host_fs_open_read_streams_mixed_case_and_maps_not_found() {
        use std::io::{Read, Seek, SeekFrom};

        let root = unique_temp_dir("host_open_read");
        let vfs = HostFs::with_root(&root);
        vfs.write_atomic("KotrDemo.avi", b"RIFF_HEADER_PAYLOAD_TAIL")
            .unwrap();

        let mut reader = vfs.open_read(r".\kotrdemo.AVI").unwrap();
        let mut head = [0u8; 4];
        reader.read_exact(&mut head).unwrap();
        assert_eq!(&head, b"RIFF");

        reader.seek(SeekFrom::Start(12)).unwrap();
        let mut mid = [0u8; 7];
        reader.read_exact(&mut mid).unwrap();
        assert_eq!(&mid, b"PAYLOAD");

        assert!(matches!(
            vfs.open_read("NoSuchMovie.avi"),
            Err(VfsError::NotFound(_))
        ));

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn host_fs_resolves_case_insensitively_beneath_execute_only_ancestors() {
        use std::os::unix::fs::PermissionsExt;

        let outer = unique_temp_dir("host_exec_only");
        let locked = outer.join("locked");
        let game = locked.join("game");
        let common = game.join("COMMON");
        fs::create_dir_all(&common).unwrap();
        fs::write(common.join("COMMON.RES"), b"res-data").unwrap();
        fs::write(game.join("kotrDemo.avi"), b"avi-data").unwrap();

        // Mirror Android's `/data/user/0` (drwx--x--x): traversable (+x), non-listable (-r).
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o111)).unwrap();

        let vfs = HostFs::with_root(&game);
        // `for_write = true` bypasses the fast-path `Path::exists()` check so the component
        // directory walk is exercised even on case-insensitive macOS APFS hosts.
        let res_resolved = vfs.resolve_path("COMMON/COMMON.res", true).unwrap();
        let avi_resolved = vfs.resolve_path("KotrDemo.avi", true).unwrap();
        let res_bytes = vfs.read("COMMON/COMMON.res").unwrap();
        let avi_bytes = vfs.read("KotrDemo.avi").unwrap();

        // Also verify unrooted absolute paths passing through the execute-only ancestor.
        let unrooted = HostFs::new();
        let abs_res = format!("{}/COMMON/COMMON.res", game.to_string_lossy());
        let abs_resolved = unrooted.resolve_path(&abs_res, true).unwrap();

        // Restore permissions before assertions so cleanup always succeeds.
        let _ = fs::set_permissions(&locked, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&outer);

        assert!(
            res_resolved.ends_with("COMMON/COMMON.RES"),
            "expected exact on-disk casing, got {res_resolved}"
        );
        assert!(
            avi_resolved.ends_with("kotrDemo.avi"),
            "expected exact on-disk casing, got {avi_resolved}"
        );
        assert!(
            abs_resolved.ends_with("COMMON/COMMON.RES"),
            "expected exact on-disk casing for absolute path, got {abs_resolved}"
        );
        assert_eq!(res_bytes, b"res-data");
        assert_eq!(avi_bytes, b"avi-data");
    }

    #[test]
    fn rooted_host_fs_confines_paths_and_collapses_safe_parent_segments() {
        let root = unique_temp_dir("host_confinement");
        let vfs = HostFs::with_root(&root);
        vfs.create_dir_all("COMMON").unwrap();
        vfs.write_atomic("COMMON/ap.res", b"ok").unwrap();

        // Safe internal `..` resolves inside root; `.` and `""` stay at root.
        assert_eq!(vfs.read(r"ENV\..\common\AP.RES").unwrap(), b"ok");
        assert_eq!(vfs.list_dir("").unwrap(), vfs.list_dir(".").unwrap());

        // Parent escape and absolute paths must fail closed with InvalidPath.
        for bad in [
            "../outside.pl1",
            "COMMON/../../outside.pl1",
            "/tmp/outside.pl1",
            r"\\server\share\file.pl1",
            r"C:\Windows\win.ini",
        ] {
            assert!(
                matches!(vfs.read(bad), Err(VfsError::InvalidPath(_))),
                "read({bad}) should be rejected"
            );
            assert!(
                matches!(vfs.write_atomic(bad, b"x"), Err(VfsError::InvalidPath(_))),
                "write_atomic({bad}) should be rejected"
            );
            assert!(
                matches!(vfs.stat(bad), Err(VfsError::InvalidPath(_))),
                "stat({bad}) should be rejected"
            );
            assert!(
                matches!(vfs.remove_file(bad), Err(VfsError::InvalidPath(_))),
                "remove_file({bad}) should be rejected"
            );
        }

        // Unrooted HostFs::new() still accepts absolute paths.
        let unrooted = HostFs::new();
        let abs = root.join("COMMON/ap.res");
        assert_eq!(unrooted.read(&abs.to_string_lossy()).unwrap(), b"ok");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_preserves_existing_file_when_temp_creation_fails() {
        use std::os::unix::fs::PermissionsExt;

        let root = unique_temp_dir("host_atomic_preserve");
        let vfs = HostFs::with_root(&root);
        vfs.write_atomic("DRIVER.PL1", b"precious-save-data")
            .unwrap();

        // Disallow creating sibling temp files in root while target file remains writable.
        fs::set_permissions(&root, fs::Permissions::from_mode(0o555)).unwrap();
        let res = vfs.write_atomic("DRIVER.PL1", b"corrupted");
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();

        assert!(matches!(res, Err(VfsError::Io(_))));
        assert_eq!(vfs.read("DRIVER.PL1").unwrap(), b"precious-save-data");

        let _ = fs::remove_dir_all(&root);
    }
}
