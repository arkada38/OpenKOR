//! OS-safe Steamworks library discovery and binary header architecture pre-checks.

use std::collections::{BTreeSet, VecDeque};
use std::fs::File;
use std::io::Read;
#[cfg(windows)]
use std::io::{Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Expected Steamworks shared library filename for the current OS & pointer width.
#[cfg(target_os = "macos")]
pub const STEAM_LIB_FILENAME: &str = "libsteam_api.dylib";
#[cfg(all(unix, not(target_os = "macos")))]
pub const STEAM_LIB_FILENAME: &str = "libsteam_api.so";
#[cfg(all(windows, target_pointer_width = "32"))]
pub const STEAM_LIB_FILENAME: &str = "steam_api.dll";
#[cfg(all(windows, target_pointer_width = "64"))]
pub const STEAM_LIB_FILENAME: &str = "steam_api64.dll";

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const MAX_SCAN_DEPTH: usize = 6;
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
const MAX_VISITED_DIRS: usize = 4096;

/// Mach-O CPU type constants.
#[allow(dead_code)]
pub const MACHO_CPU_X86_64: u32 = 0x0100_0007;
#[allow(dead_code)]
pub const MACHO_CPU_ARM64: u32 = 0x0100_000C;

/// ELF64 `e_machine` constants.
#[allow(dead_code)]
pub const ELF_MACHINE_X86_64: u16 = 62;
#[allow(dead_code)]
pub const ELF_MACHINE_AARCH64: u16 = 183;

/// PE/COFF `Machine` constants.
#[allow(dead_code)]
pub const PE_MACHINE_I386: u16 = 0x014C;
#[allow(dead_code)]
pub const PE_MACHINE_AMD64: u16 = 0x8664;
#[allow(dead_code)]
pub const PE_MACHINE_ARM64: u16 = 0xAA64;

/// Configuration for deterministic Steamworks library discovery.
#[derive(Debug, Clone)]
pub struct DiscoveryConfig {
    pub explicit_lib: Option<PathBuf>,
    pub env_lib: Option<PathBuf>,
    pub exe_dir: Option<PathBuf>,
    pub game_dir: Option<PathBuf>,
    #[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
    pub auto_discover: bool,
}

/// Discovers candidate Steamworks libraries in strict priority order.
#[must_use]
pub fn discover_candidates(cfg: &DiscoveryConfig) -> Vec<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut push_if_file = |path: PathBuf| {
        if path.is_file() && seen.insert(path.clone()) {
            out.push(path);
        }
    };

    // 1. Explicit `--lib`
    if let Some(p) = &cfg.explicit_lib {
        push_if_file(p.clone());
    }
    // 2. `OPENKOR_STEAM_API_LIB`
    if let Some(p) = &cfg.env_lib {
        push_if_file(p.clone());
    }
    // 3. Sibling of executable (plus macOS `.app/Contents/Frameworks` and `.app` parent)
    if let Some(exe_dir) = &cfg.exe_dir {
        push_if_file(exe_dir.join(STEAM_LIB_FILENAME));
        #[cfg(target_os = "macos")]
        {
            if let Some(contents) = macos_app_contents_dir(exe_dir) {
                push_if_file(contents.join("Frameworks").join(STEAM_LIB_FILENAME));
                if let Some(bundle_parent) = contents.parent().and_then(Path::parent) {
                    push_if_file(bundle_parent.join(STEAM_LIB_FILENAME));
                }
            }
        }
    }
    // 4. `--game-dir` root (e.g. Windows retail Steam HT2 `steam_api.dll` or user-copied `.dylib`/`.so`)
    if let Some(game_dir) = &cfg.game_dir {
        push_if_file(game_dir.join(STEAM_LIB_FILENAME));
    }

    // 5. Bounded macOS/Linux Steam `libraryfolders.vdf` auto-discovery (NEVER runs on Windows)
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if cfg.auto_discover
        && let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
    {
        for found in discover_steam_libraries_unix(&home, cfg!(target_os = "macos")) {
            push_if_file(found);
        }
    }

    out
}

#[cfg(target_os = "macos")]
fn macos_app_contents_dir(exe_dir: &Path) -> Option<&Path> {
    if !exe_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("MacOS"))
    {
        return None;
    }
    let contents = exe_dir.parent()?;
    if !contents
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("Contents"))
    {
        return None;
    }
    let bundle = contents.parent()?;
    bundle
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("app"))
        .then_some(contents)
}

/// Parses `"path" "..."` entries from a Steam `libraryfolders.vdf` file.
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
#[must_use]
pub fn parse_libraryfolders_vdf(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for line in text.lines() {
        let mut quoted = Vec::new();
        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            if c == '"' {
                let mut buf = String::new();
                while let Some(ch) = chars.next() {
                    if ch == '\\' {
                        if let Some(next) = chars.next() {
                            buf.push(next);
                        }
                    } else if ch == '"' {
                        break;
                    } else {
                        buf.push(ch);
                    }
                }
                quoted.push(buf);
            }
        }
        if quoted.len() >= 2 && quoted[0].eq_ignore_ascii_case("path") {
            let trimmed = quoted[1].trim();
            if !trimmed.is_empty() {
                let pb = PathBuf::from(trimmed);
                if seen.insert(pb.clone()) {
                    out.push(pb);
                }
            }
        }
    }
    out
}

/// Returns `true` if `path` falls under a macOS TCC-protected root (`/Volumes`, `~/Desktop`,
/// `~/Documents`, or `~/Downloads`), matched case-insensitively on path components.
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
#[must_use]
pub fn is_macos_tcc_protected_path(path: &Path, home: &Path) -> bool {
    let lower_path = normalize_ascii_lower(path);
    if lower_path == "/volumes" || lower_path.starts_with("/volumes/") {
        return true;
    }
    let lower_home = normalize_ascii_lower(home);
    let home_prefix = lower_home.trim_end_matches('/');
    if home_prefix.is_empty() {
        return false;
    }
    for protected in ["desktop", "documents", "downloads"] {
        let root = format!("{home_prefix}/{protected}");
        if lower_path == root || lower_path.starts_with(&format!("{root}/")) {
            return true;
        }
    }
    false
}

#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
fn normalize_ascii_lower(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase()
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn discover_steam_libraries_unix(home: &Path, is_macos: bool) -> Vec<PathBuf> {
    let steam_roots: Vec<PathBuf> = if is_macos {
        vec![home.join("Library/Application Support/Steam")]
    } else {
        vec![
            home.join(".local/share/Steam"),
            home.join(".steam/steam"),
            home.join(".var/app/com.valvesoftware.Steam/.local/share/Steam"),
        ]
    };

    let mut lib_roots = Vec::new();
    let mut seen_roots = BTreeSet::new();
    let dedup_key = |p: &Path| -> PathBuf {
        if is_macos {
            p.to_path_buf()
        } else {
            std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
        }
    };
    for root in steam_roots {
        if !root.is_dir() {
            continue;
        }
        if seen_roots.insert(dedup_key(&root)) {
            lib_roots.push(root.clone());
        }
        let vdf = root.join("steamapps/libraryfolders.vdf");
        if let Ok(text) = std::fs::read_to_string(&vdf) {
            for lib in parse_libraryfolders_vdf(&text) {
                if is_macos && is_macos_tcc_protected_path(&lib, home) {
                    continue;
                }
                if seen_roots.insert(dedup_key(&lib)) {
                    lib_roots.push(lib);
                }
            }
        }
    }

    let mut candidates = Vec::new();
    for lib_root in lib_roots {
        if is_macos && is_macos_tcc_protected_path(&lib_root, home) {
            continue;
        }
        let common = lib_root.join("steamapps/common");
        if !common.is_dir() {
            continue;
        }
        scan_common_dir(
            &common,
            STEAM_LIB_FILENAME,
            if is_macos { Some(home) } else { None },
            &mut candidates,
        );
    }
    candidates
}

/// Bounded deterministic breadth-first scan of `common_dir` for `target_filename`, skipping symlinks
/// and (when `macos_home` is `Some`) any TCC-protected directory.
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
pub fn scan_common_dir(
    common_dir: &Path,
    target_filename: &str,
    macos_home: Option<&Path>,
    out: &mut Vec<PathBuf>,
) {
    let mut queue = VecDeque::new();
    queue.push_back((common_dir.to_path_buf(), 0usize));
    let mut visited_dirs = 0usize;

    while let Some((dir, depth)) = queue.pop_front() {
        if visited_dirs >= MAX_VISITED_DIRS {
            break;
        }
        if let Some(home) = macos_home
            && is_macos_tcc_protected_path(&dir, home)
        {
            continue;
        }
        visited_dirs += 1;

        let Ok(read_dir) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
        entries.sort_by_key(|e| e.file_name());

        for entry in entries {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let path = entry.path();
            if ft.is_file() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(target_filename))
                {
                    out.push(path);
                }
            } else if ft.is_dir() && depth < MAX_SCAN_DEPTH {
                queue.push_back((path, depth + 1));
            }
        }
    }
}

/// Checks whether a Mach-O thin or Universal Fat binary contains `expected_cputype`.
#[allow(dead_code)]
#[must_use]
pub fn macho_has_arch(bytes: &[u8], expected_cputype: u32) -> bool {
    if bytes.len() < 8 {
        return false;
    }
    let magic_be = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    match magic_be {
        // 64-bit little-endian Mach-O (`0xfeedfacf` -> bytes CF FA ED FE)
        0xCFFA_EDFE => {
            let cputype = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            cputype == expected_cputype
        }
        // 64-bit big-endian Mach-O (`0xfeedfacf` -> bytes FE ED FA CF)
        0xFEED_FACF => {
            let cputype = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            cputype == expected_cputype
        }
        // Universal Fat32 (`0xcafebabe`, big-endian header & 20-byte arch entries)
        0xCAFE_BABE => {
            let nfat = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
            let count = nfat.min(32);
            for i in 0..count {
                let off = 8 + i * 20;
                if off + 4 > bytes.len() {
                    break;
                }
                let cputype = u32::from_be_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
                if cputype == expected_cputype {
                    return true;
                }
            }
            false
        }
        // Universal Fat64 (`0xcafebabf`, big-endian header & 32-byte arch entries)
        0xCAFE_BABF => {
            let nfat = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
            let count = nfat.min(32);
            for i in 0..count {
                let off = 8 + i * 32;
                if off + 4 > bytes.len() {
                    break;
                }
                let cputype = u32::from_be_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
                if cputype == expected_cputype {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Checks whether a 64-bit little-endian ELF binary has `e_machine == expected_machine`.
#[allow(dead_code)]
#[must_use]
pub fn elf64_has_machine(bytes: &[u8], expected_machine: u16) -> bool {
    if bytes.len() < 20 {
        return false;
    }
    if &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
        return false;
    }
    let machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    machine == expected_machine
}

/// Checks whether a PE/COFF binary header has `Machine == expected_machine`.
#[allow(dead_code)]
#[must_use]
pub fn pe_has_machine(bytes: &[u8], expected_machine: u16) -> bool {
    if bytes.len() < 64 || &bytes[0..2] != b"MZ" {
        return false;
    }
    let e_lfanew = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]) as usize;
    if e_lfanew.checked_add(6).is_none_or(|end| end > bytes.len()) {
        return false;
    }
    if &bytes[e_lfanew..e_lfanew + 4] != b"PE\0\0" {
        return false;
    }
    let machine = u16::from_le_bytes([bytes[e_lfanew + 4], bytes[e_lfanew + 5]]);
    machine == expected_machine
}

/// Pre-checks the on-disk binary architecture header against the running host architecture
/// before invoking `dlopen` / `LoadLibraryW`.
#[must_use]
pub fn matches_host_arch(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0u8; 4096];
    let Ok(n) = file.read(&mut header) else {
        return false;
    };
    let buf = &header[..n];

    #[cfg(target_os = "macos")]
    {
        #[cfg(target_arch = "aarch64")]
        let expected = MACHO_CPU_ARM64;
        #[cfg(target_arch = "x86_64")]
        let expected = MACHO_CPU_X86_64;
        macho_has_arch(buf, expected)
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        #[cfg(target_arch = "x86_64")]
        let expected = ELF_MACHINE_X86_64;
        #[cfg(target_arch = "aarch64")]
        let expected = ELF_MACHINE_AARCH64;
        elf64_has_machine(buf, expected)
    }

    #[cfg(windows)]
    {
        #[cfg(target_arch = "x86")]
        let expected = PE_MACHINE_I386;
        #[cfg(target_arch = "x86_64")]
        let expected = PE_MACHINE_AMD64;
        #[cfg(target_arch = "aarch64")]
        let expected = PE_MACHINE_ARM64;

        if pe_has_machine(buf, expected) {
            return true;
        }
        // Fallback when `e_lfanew` + 6 bytes extends beyond the initial 4 KiB read (capped at 64 KiB).
        if buf.len() >= 64 && &buf[0..2] == b"MZ" {
            let e_lfanew = u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]);
            if (4091..=65_536).contains(&e_lfanew)
                && file.seek(SeekFrom::Start(u64::from(e_lfanew))).is_ok()
            {
                let mut sig = [0u8; 6];
                if file.read_exact(&mut sig).is_ok() && &sig[0..4] == b"PE\0\0" {
                    return u16::from_le_bytes([sig[4], sig[5]]) == expected;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn make_temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "openkor_steam_bridge_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn parse_libraryfolders_vdf_extracts_unique_unescaped_paths() {
        let vdf = r#"
"libraryfolders"
{
    "0"
    {
        "path"      "/Users/alice/Library/Application Support/Steam"
        "label"     ""
    }
    "1"
    {
        "path"      "/Volumes/ExternalSSD/SteamLibrary"
    }
    "2"
    {
        "path"      "C:\\Program Files (x86)\\Steam"
    }
    "3"
    {
        "path"      "/Users/alice/Library/Application Support/Steam"
    }
}
"#;
        let paths = parse_libraryfolders_vdf(vdf);
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/Users/alice/Library/Application Support/Steam"),
                PathBuf::from("/Volumes/ExternalSSD/SteamLibrary"),
                PathBuf::from(r"C:\Program Files (x86)\Steam"),
            ]
        );
    }

    #[test]
    fn macos_tcc_filter_blocks_volumes_and_user_protected_folders_case_insensitively() {
        let home = Path::new("/Users/Alice");
        assert!(is_macos_tcc_protected_path(
            Path::new("/Volumes/GameDrive/Steam"),
            home
        ));
        assert!(is_macos_tcc_protected_path(Path::new("/volumes/usb"), home));
        assert!(is_macos_tcc_protected_path(
            Path::new("/Users/alice/Documents/SteamLib"),
            home
        ));
        assert!(is_macos_tcc_protected_path(
            Path::new("/Users/ALICE/Desktop"),
            home
        ));
        assert!(is_macos_tcc_protected_path(
            Path::new("/Users/alice/Downloads/Steamworks"),
            home
        ));
        assert!(!is_macos_tcc_protected_path(
            Path::new("/Users/alice/Library/Application Support/Steam"),
            home
        ));
        assert!(!is_macos_tcc_protected_path(
            Path::new("/Users/alice/DocumentsBackup/Steam"),
            home
        ));
    }

    #[test]
    fn macho_elf_and_pe_header_parsers_validate_architectures() {
        // Thin Mach-O 64-bit LE arm64
        let mut thin_arm64 = [0u8; 16];
        thin_arm64[0..4].copy_from_slice(&0xFEED_FACFu32.to_le_bytes());
        thin_arm64[4..8].copy_from_slice(&MACHO_CPU_ARM64.to_le_bytes());
        assert!(macho_has_arch(&thin_arm64, MACHO_CPU_ARM64));
        assert!(!macho_has_arch(&thin_arm64, MACHO_CPU_X86_64));

        // Universal Fat32 containing x86_64 + arm64
        let mut fat = vec![0u8; 8 + 2 * 20];
        fat[0..4].copy_from_slice(&0xCAFE_BABEu32.to_be_bytes());
        fat[4..8].copy_from_slice(&2u32.to_be_bytes());
        fat[8..12].copy_from_slice(&MACHO_CPU_X86_64.to_be_bytes());
        fat[28..32].copy_from_slice(&MACHO_CPU_ARM64.to_be_bytes());
        assert!(macho_has_arch(&fat, MACHO_CPU_X86_64));
        assert!(macho_has_arch(&fat, MACHO_CPU_ARM64));

        // ELF64 x86_64
        let mut elf = [0u8; 24];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[18..20].copy_from_slice(&ELF_MACHINE_X86_64.to_le_bytes());
        assert!(elf64_has_machine(&elf, ELF_MACHINE_X86_64));
        assert!(!elf64_has_machine(&elf, ELF_MACHINE_AARCH64));

        // PE32 i386
        let mut pe = vec![0u8; 128];
        pe[0..2].copy_from_slice(b"MZ");
        pe[60..64].copy_from_slice(&0x40u32.to_le_bytes());
        pe[0x40..0x44].copy_from_slice(b"PE\0\0");
        pe[0x44..0x46].copy_from_slice(&PE_MACHINE_I386.to_le_bytes());
        assert!(pe_has_machine(&pe, PE_MACHINE_I386));
        assert!(!pe_has_machine(&pe, PE_MACHINE_AMD64));
    }

    #[test]
    fn scan_common_dir_respects_priority_and_skips_symlinks() {
        let root = make_temp_dir("scan");
        let common = root.join("common");
        let game_a = common.join("GameA/Contents/MacOS");
        std::fs::create_dir_all(&game_a).expect("mkdir game_a");
        let lib_a = game_a.join("libsteam_api.dylib");
        std::fs::write(&lib_a, b"dummy").expect("write lib_a");

        #[cfg(unix)]
        {
            let linked_target = root.join("OutsideTarget");
            std::fs::create_dir_all(&linked_target).expect("mkdir outside");
            std::fs::write(linked_target.join("libsteam_api.dylib"), b"dummy")
                .expect("write outside lib");
            let symlink_dir = common.join("GameB_Link");
            std::os::unix::fs::symlink(&linked_target, &symlink_dir).expect("create symlink");
        }

        let mut found = Vec::new();
        scan_common_dir(&common, "libsteam_api.dylib", None, &mut found);
        assert_eq!(found, vec![lib_a]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn discover_candidates_preserves_strict_priority_order() {
        let root = make_temp_dir("prio");
        let explicit = root.join("explicit.bin");
        let env_p = root.join("env.bin");
        let exe_dir = root.join("exe");
        let game_dir = root.join("game");
        std::fs::create_dir_all(&exe_dir).expect("mkdir exe");
        std::fs::create_dir_all(&game_dir).expect("mkdir game");
        std::fs::write(&explicit, b"1").expect("write explicit");
        std::fs::write(&env_p, b"2").expect("write env");
        let exe_lib = exe_dir.join(STEAM_LIB_FILENAME);
        let game_lib = game_dir.join(STEAM_LIB_FILENAME);
        std::fs::write(&exe_lib, b"3").expect("write exe_lib");
        std::fs::write(&game_lib, b"4").expect("write game_lib");

        let cfg = DiscoveryConfig {
            explicit_lib: Some(explicit.clone()),
            env_lib: Some(env_p.clone()),
            exe_dir: Some(exe_dir),
            game_dir: Some(game_dir),
            auto_discover: false,
        };
        assert_eq!(
            discover_candidates(&cfg),
            vec![explicit, env_p, exe_lib, game_lib]
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
