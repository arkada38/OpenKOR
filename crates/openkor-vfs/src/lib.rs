#![forbid(unsafe_code)]

//! Pure-Rust, zero-dependency virtual filesystem abstraction for `OpenKOR`.
//!
//! All Rust game crates route asset and save I/O through [`Vfs`] rather than
//! hardcoding `std::fs::File::open`, keeping lookups case-insensitive across
//! Windows, Linux (`ext4`), macOS, and Android scoped storage / SAF.

mod host;
mod memory;
mod overlay;

use std::fmt;

pub use host::HostFs;
pub use memory::MemoryVfs;
pub use overlay::OverlayVfs;

/// Typed errors returned by [`Vfs`] operations.
#[derive(Debug)]
pub enum VfsError {
    NotFound(String),
    InvalidPath(String),
    Io(std::io::Error),
}

impl fmt::Display for VfsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(p) => write!(f, "path not found: {p}"),
            Self::InvalidPath(p) => write!(f, "invalid VFS path: {p}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for VfsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::NotFound(_) | Self::InvalidPath(_) => None,
        }
    }
}

impl From<std::io::Error> for VfsError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// File or directory metadata with nanosecond modification timestamp precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VfsMetadata {
    pub size: u64,
    /// Nanoseconds since Unix epoch (`1970-01-01T00:00:00Z`), or `0` if
    /// unavailable on the backend.
    pub mtime_nanos: i128,
    pub is_dir: bool,
}

/// Single entry returned by [`Vfs::list_dir`] (deterministically ordered by name).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct VfsDirEntry {
    pub name: String,
    pub is_dir: bool,
}

/// Streaming seekable reader returned by [`Vfs::open_read`].
pub trait VfsReadSeek: std::io::Read + std::io::Seek + Send {}

impl<T: std::io::Read + std::io::Seek + Send> VfsReadSeek for T {}

/// Platform-agnostic, case-insensitive virtual filesystem interface.
pub trait Vfs: Send + Sync {
    fn read(&self, path: &str) -> Result<Vec<u8>, VfsError>;
    /// Reads every existing copy of `path` across stacked layers in bottom-to-top precedence order
    /// (`base` first, highest-priority overlay last), skipping `VfsError::NotFound` layers and
    /// propagating non-`NotFound` errors (`InvalidPath`, `Io`) immediately.
    fn read_all_layers(&self, path: &str) -> Result<Vec<Vec<u8>>, VfsError> {
        match self.read(path) {
            Ok(bytes) => Ok(vec![bytes]),
            Err(VfsError::NotFound(_)) => Ok(Vec::new()),
            Err(err) => Err(err),
        }
    }
    fn open_read(&self, path: &str) -> Result<Box<dyn VfsReadSeek>, VfsError> {
        Ok(Box::new(std::io::Cursor::new(self.read(path)?)))
    }
    fn write(&self, path: &str, data: &[u8]) -> Result<(), VfsError>;
    fn write_atomic(&self, path: &str, data: &[u8]) -> Result<(), VfsError>;
    fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError>;
    fn list_dir(&self, dir: &str) -> Result<Vec<VfsDirEntry>, VfsError>;
    fn create_dir_all(&self, path: &str) -> Result<(), VfsError>;
    fn remove_file(&self, path: &str) -> Result<(), VfsError>;
}

/// Normalizes Windows backslashes (`\`) to `/`, collapses redundant slashes
/// while preserving UNC `//` roots and Windows drive prefixes (`C:/`, `C:`),
/// and trims trailing slashes on non-root paths.
#[must_use]
pub fn normalize_separators(path: &str) -> String {
    if path.is_empty() {
        return String::new();
    }
    let bytes = path.as_bytes();
    let is_unc = bytes.len() >= 2
        && (bytes[0] == b'/' || bytes[0] == b'\\')
        && (bytes[1] == b'/' || bytes[1] == b'\\');

    let mut out = String::with_capacity(path.len());
    let mut prev_slash = false;
    for (idx, ch) in path.chars().enumerate() {
        let c = if ch == '\\' { '/' } else { ch };
        if c == '/' {
            if (is_unc && idx < 2) || !prev_slash {
                out.push('/');
            }
            prev_slash = true;
        } else {
            out.push(c);
            prev_slash = false;
        }
    }

    // Preserve root paths: "/", "//", "C:/"
    while out.len() > 1 && out.ends_with('/') {
        if is_unc && out.len() == 2 {
            break;
        }
        if out.len() == 3 && out.as_bytes()[0].is_ascii_alphabetic() && out.as_bytes()[1] == b':' {
            break;
        }
        out.pop();
    }
    out
}

/// ASCII case-insensitive glob matching (`*` and `?`) over arbitrary bytes,
/// matching Win32 / `Platform_WildcardMatchNoCase` (`*` and `*.*` match any
/// filename).
#[must_use]
pub fn wildcard_match_nocase_bytes(pattern: &[u8], name: &[u8]) -> bool {
    if pattern == b"*" || pattern == b"*.*" {
        return true;
    }
    let mut p = 0usize;
    let mut s = 0usize;
    let mut star: Option<usize> = None;
    let mut star_s = 0usize;

    while s < name.len() {
        if p < pattern.len() && pattern[p] == b'*' {
            star = Some(p);
            p += 1;
            star_s = s;
        } else if p < pattern.len()
            && (pattern[p] == b'?' || pattern[p].eq_ignore_ascii_case(&name[s]))
        {
            p += 1;
            s += 1;
        } else if let Some(st) = star {
            p = st + 1;
            star_s += 1;
            s = star_s;
        } else {
            return false;
        }
    }
    while p < pattern.len() && pattern[p] == b'*' {
        p += 1;
    }
    p == pattern.len()
}

/// ASCII case-insensitive glob matching (`*` and `?`) over UTF-8 strings.
#[must_use]
pub fn wildcard_match_nocase(pattern: &str, name: &str) -> bool {
    wildcard_match_nocase_bytes(pattern.as_bytes(), name.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_separators_handles_windows_unc_and_posix() {
        assert_eq!(normalize_separators(""), "");
        assert_eq!(
            normalize_separators(r".\COMMON\\Common1.ovl"),
            "./COMMON/Common1.ovl"
        );
        assert_eq!(normalize_separators(r"foo\bar\"), "foo/bar");
        assert_eq!(
            normalize_separators(r"C:\\game\\TRUCK.INI"),
            "C:/game/TRUCK.INI"
        );
        assert_eq!(normalize_separators(r"C:\"), "C:/");
        assert_eq!(
            normalize_separators(r"\\server\share\dir\\"),
            "//server/share/dir"
        );
        assert_eq!(normalize_separators("/"), "/");
    }

    #[test]
    fn wildcard_match_nocase_matches_win32_semantics() {
        assert!(wildcard_match_nocase("*", "anything"));
        assert!(wildcard_match_nocase("*.*", "no_extension"));
        assert!(wildcard_match_nocase("*.pl1", "SAVE01.PL1"));
        assert!(wildcard_match_nocase("sav?.TR", "SAV1.tr"));
        assert!(!wildcard_match_nocase("sav?.TR", "SAV12.tr"));
        assert!(wildcard_match_nocase("a*b*c", "AxxByyC"));
        assert!(!wildcard_match_nocase("*.res", "common1.b3d"));
        assert!(wildcard_match_nocase("", ""));
        assert!(!wildcard_match_nocase("", "a"));
    }

    #[test]
    fn memory_vfs_open_read_streams_and_seeks_and_reports_not_found() {
        use std::io::{Read, Seek, SeekFrom};

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("Movies").unwrap();
        vfs.write("Movies/Kotr.avi", b"0123456789abcdef").unwrap();

        let mut reader = vfs.open_read(r".\movies\KOTR.AVI").unwrap();
        let mut buf = [0u8; 4];
        reader.seek(SeekFrom::Start(6)).unwrap();
        reader.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"6789");
        assert_eq!(reader.seek(SeekFrom::End(0)).unwrap(), 16);

        assert!(matches!(
            vfs.open_read("Movies/Missing.avi"),
            Err(VfsError::NotFound(_))
        ));
    }
}
