use std::collections::BTreeMap;
use std::sync::Arc;

use crate::{Vfs, VfsDirEntry, VfsError, VfsMetadata, VfsReadSeek};

/// Layered case-insensitive [`Vfs`] stacking ordered read-only overlays over a writable base layer.
///
/// Read operations (`read`, `open_read`, `stat`) search `overlays` from index `0` (highest
/// priority) down to `base`, falling through only on [`VfsError::NotFound`]. Directory listings
/// merge entries deterministically with higher-priority layers winning case-insensitive collisions.
/// All mutations (`write`, `write_atomic`, `create_dir_all`, `remove_file`) target `base` only.
pub struct OverlayVfs {
    overlays: Vec<Arc<dyn Vfs>>,
    base: Arc<dyn Vfs>,
}

impl OverlayVfs {
    /// Creates an overlay VFS with read-only `overlays` (index `0` = highest priority) over `base`.
    #[must_use]
    pub fn new(overlays: Vec<Arc<dyn Vfs>>, base: Arc<dyn Vfs>) -> Self {
        Self { overlays, base }
    }

    fn read_layers(&self) -> impl Iterator<Item = &dyn Vfs> {
        self.overlays
            .iter()
            .map(Arc::as_ref)
            .chain(std::iter::once(self.base.as_ref()))
    }
}

impl Vfs for OverlayVfs {
    fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
        for layer in self.read_layers() {
            match layer.read(path) {
                Ok(bytes) => return Ok(bytes),
                Err(VfsError::NotFound(_)) => continue,
                Err(err) => return Err(err),
            }
        }
        Err(VfsError::NotFound(path.to_owned()))
    }

    fn read_all_layers(&self, path: &str) -> Result<Vec<Vec<u8>>, VfsError> {
        let mut out = self.base.read_all_layers(path)?;
        for layer in self.overlays.iter().rev() {
            out.extend(layer.read_all_layers(path)?);
        }
        Ok(out)
    }

    fn open_read(&self, path: &str) -> Result<Box<dyn VfsReadSeek>, VfsError> {
        for layer in self.read_layers() {
            match layer.open_read(path) {
                Ok(reader) => return Ok(reader),
                Err(VfsError::NotFound(_)) => continue,
                Err(err) => return Err(err),
            }
        }
        Err(VfsError::NotFound(path.to_owned()))
    }

    fn write(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        self.base.write(path, data)
    }

    fn write_atomic(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        self.base.write_atomic(path, data)
    }

    fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
        for layer in self.read_layers() {
            match layer.stat(path) {
                Ok(meta) => return Ok(meta),
                Err(VfsError::NotFound(_)) => continue,
                Err(err) => return Err(err),
            }
        }
        Err(VfsError::NotFound(path.to_owned()))
    }

    fn list_dir(&self, dir: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
        let mut found_any = false;
        let mut merged: BTreeMap<String, VfsDirEntry> = BTreeMap::new();
        for layer in self.read_layers() {
            match layer.list_dir(dir) {
                Ok(entries) => {
                    found_any = true;
                    for entry in entries {
                        let key = entry.name.to_ascii_lowercase();
                        merged.entry(key).or_insert(entry);
                    }
                }
                Err(VfsError::NotFound(_)) => continue,
                Err(VfsError::Io(ref err))
                    if found_any && err.kind() == std::io::ErrorKind::NotADirectory =>
                {
                    break;
                }
                Err(err) => return Err(err),
            }
        }
        if !found_any {
            return Err(VfsError::NotFound(dir.to_owned()));
        }
        let mut out: Vec<VfsDirEntry> = merged.into_values().collect();
        out.sort();
        Ok(out)
    }

    fn create_dir_all(&self, path: &str) -> Result<(), VfsError> {
        self.base.create_dir_all(path)
    }

    fn remove_file(&self, path: &str) -> Result<(), VfsError> {
        self.base.remove_file(path)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, SeekFrom};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::{HostFs, MemoryVfs};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "openkor_overlay_vfs_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn overlay_precedence_and_case_insensitive_lookup_over_memory_vfs() {
        let base = Arc::new(MemoryVfs::new());
        base.create_dir_all("ENV").unwrap();
        base.write("ENV/ap.res", b"base-ap").unwrap();
        base.write("TRUCK.INI", b"base-ini").unwrap();

        let mid = Arc::new(MemoryVfs::new());
        mid.create_dir_all("env").unwrap();
        mid.write("env/AP.RES", b"mid-ap").unwrap();
        mid.write("env/extra.b3d", b"mid-extra").unwrap();

        let top = Arc::new(MemoryVfs::new());
        top.create_dir_all("ENV").unwrap();
        top.write("ENV/Ap.Res", b"top-ap-bytes").unwrap();
        top.create_dir_all("ONLY_TOP_EMPTY").unwrap();

        let overlay = OverlayVfs::new(vec![top.clone(), mid.clone()], base.clone());

        assert_eq!(overlay.read(r".\env\ap.res").unwrap(), b"top-ap-bytes");
        assert_eq!(overlay.read("ENV/EXTRA.B3D").unwrap(), b"mid-extra");
        assert_eq!(overlay.read("truck.ini").unwrap(), b"base-ini");
        assert_eq!(overlay.stat("env/ap.res").unwrap().size, 12);

        // open_read streams from highest-priority layer.
        let mut rdr = overlay.open_read("ENV/AP.RES").unwrap();
        let mut slice = [0u8; 6];
        rdr.seek(SeekFrom::Start(4)).unwrap();
        rdr.read_exact(&mut slice).unwrap();
        assert_eq!(&slice, b"ap-byt");

        // list_dir merges layers deterministically, deduplicating case-insensitively with top winning.
        let entries = overlay.list_dir("env").unwrap();
        assert_eq!(
            entries,
            vec![
                VfsDirEntry {
                    name: "Ap.Res".to_owned(),
                    is_dir: false,
                },
                VfsDirEntry {
                    name: "extra.b3d".to_owned(),
                    is_dir: false,
                },
            ]
        );

        // Empty overlay-only directory returns Ok(vec![]), missing dir returns NotFound.
        assert_eq!(overlay.list_dir("only_top_empty").unwrap(), Vec::new());
        assert!(matches!(
            overlay.list_dir("no_such_dir"),
            Err(VfsError::NotFound(_))
        ));

        // Non-NotFound error (InvalidPath) propagates immediately instead of falling through.
        assert!(matches!(
            overlay.read("../escape"),
            Err(VfsError::InvalidPath(_))
        ));
        assert!(matches!(
            overlay.stat("../escape"),
            Err(VfsError::InvalidPath(_))
        ));
        assert!(matches!(
            overlay.open_read("../escape"),
            Err(VfsError::InvalidPath(_))
        ));
        assert!(matches!(
            overlay.list_dir("../escape"),
            Err(VfsError::InvalidPath(_))
        ));

        // Writes, atomic writes, create_dir_all, and remove_file target base exclusively.
        overlay.create_dir_all("SAVES").unwrap();
        overlay.write("SAVES/slot1.pl1", b"save1").unwrap();
        overlay.write_atomic("SAVES/slot1.pl1", b"save2").unwrap();
        assert_eq!(base.read("SAVES/slot1.pl1").unwrap(), b"save2");
        assert!(matches!(
            top.read("SAVES/slot1.pl1"),
            Err(VfsError::NotFound(_))
        ));
        assert!(matches!(
            mid.read("SAVES/slot1.pl1"),
            Err(VfsError::NotFound(_))
        ));

        // remove_file on an overlay-only file does not touch overlays and returns NotFound.
        assert!(matches!(
            overlay.remove_file("ENV/extra.b3d"),
            Err(VfsError::NotFound(_))
        ));
        assert_eq!(mid.read("env/extra.b3d").unwrap(), b"mid-extra");

        // remove_file removes base-owned file cleanly.
        overlay.remove_file("SAVES/slot1.pl1").unwrap();
        assert!(matches!(
            base.read("SAVES/slot1.pl1"),
            Err(VfsError::NotFound(_))
        ));
    }

    #[test]
    fn overlay_over_host_fs_preserves_overlays_and_propagates_io_errors() {
        let root = unique_temp_dir("host");
        let base_dir = root.join("base");
        let mod_dir = root.join("mod1");
        std::fs::create_dir_all(base_dir.join("ENV")).unwrap();
        std::fs::create_dir_all(mod_dir.join("ENV")).unwrap();
        std::fs::write(base_dir.join("ENV").join("ap.res"), b"base").unwrap();
        std::fs::write(base_dir.join("ENV").join("only_base.res"), b"only").unwrap();
        std::fs::write(mod_dir.join("ENV").join("AP.RES"), b"modded").unwrap();

        let base = Arc::new(HostFs::with_root(&base_dir));
        let mod1 = Arc::new(HostFs::with_root(&mod_dir));
        let overlay = OverlayVfs::new(vec![mod1.clone()], base.clone());

        assert_eq!(overlay.read("env/ap.res").unwrap(), b"modded");
        assert_eq!(overlay.read("env/only_base.res").unwrap(), b"only");

        let mut f = overlay.open_read("env/ap.res").unwrap();
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, b"modded");

        let entries = overlay.list_dir("env").unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "AP.RES");
        assert_eq!(entries[1].name, "only_base.res");

        // Listing a regular file in the top overlay propagates Io error (does not silently fall through).
        assert!(matches!(
            overlay.list_dir("ENV/AP.RES"),
            Err(VfsError::Io(_))
        ));

        // When an overlay directory shadows a base regular file, list_dir succeeds with overlay entries.
        std::fs::write(base_dir.join("shadowed"), b"base-file").unwrap();
        std::fs::create_dir_all(mod_dir.join("shadowed")).unwrap();
        std::fs::write(mod_dir.join("shadowed").join("mod.txt"), b"ok").unwrap();
        assert_eq!(
            overlay.list_dir("shadowed").unwrap(),
            vec![VfsDirEntry {
                name: "mod.txt".to_owned(),
                is_dir: false,
            }]
        );

        overlay.write_atomic("Driver.pl1", b"profile").unwrap();
        assert_eq!(
            std::fs::read(base_dir.join("Driver.pl1")).unwrap(),
            b"profile"
        );
        assert!(!mod_dir.join("Driver.pl1").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_all_layers_returns_bottom_to_top_flattens_nested_and_propagates_errors() {
        let base = Arc::new(MemoryVfs::new());
        base.write("materials.ini", b"base-ini").unwrap();
        base.write("only_base.txt", b"b").unwrap();

        let mod1 = Arc::new(MemoryVfs::new());
        mod1.write("MATERIALS.INI", b"mod1-ini").unwrap();

        let mod2 = Arc::new(MemoryVfs::new());
        // mod2 intentionally omits materials.ini

        let mod3 = Arc::new(MemoryVfs::new());
        mod3.write("Materials.Ini", b"mod3-ini").unwrap();

        // Single overlay stack: index 0 is highest priority (mod3 > mod2 > mod1 > base).
        let stack = OverlayVfs::new(vec![mod3.clone(), mod2.clone(), mod1.clone()], base.clone());
        assert_eq!(
            stack.read_all_layers("materials.ini").unwrap(),
            vec![
                b"base-ini".to_vec(),
                b"mod1-ini".to_vec(),
                b"mod3-ini".to_vec(),
            ]
        );
        assert_eq!(
            stack.read_all_layers("only_base.txt").unwrap(),
            vec![b"b".to_vec()]
        );
        assert!(stack.read_all_layers("missing.ini").unwrap().is_empty());

        // Nested OverlayVfs flattens cleanly in exact bottom-to-top precedence order.
        let inner = Arc::new(OverlayVfs::new(vec![mod1], base));
        let outer = OverlayVfs::new(vec![mod3, mod2], inner);
        assert_eq!(
            outer.read_all_layers("materials.ini").unwrap(),
            vec![
                b"base-ini".to_vec(),
                b"mod1-ini".to_vec(),
                b"mod3-ini".to_vec(),
            ]
        );

        // Non-NotFound errors propagate immediately.
        assert!(matches!(
            outer.read_all_layers("../escape.ini"),
            Err(VfsError::InvalidPath(_))
        ));
    }
}
