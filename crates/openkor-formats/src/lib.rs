#![forbid(unsafe_code)]

//! Pure-Rust retail I/O codecs and format parsers for `OpenKOR`.
//!
//! All internal Rust strings remain UTF-8; Windows-1251 encoding conversion
//! lives strictly at the [`cp1251`] I/O boundary.

pub mod b3d;
pub mod cfbf;
pub mod cp1251;
pub mod font;
pub mod gltf;
pub mod gzip;
pub mod ini;
pub mod msk;
pub mod ovl;
pub mod plm;
pub mod png;
pub mod resource;
pub mod scene_res;
pub mod txr;
pub mod vehicle_mod;
pub mod video;
pub mod wire;

#[cfg(test)]
pub(crate) fn collect_ext(dir: &std::path::Path, ext: &str, out: &mut Vec<std::path::PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_ext(&p, ext, out);
            } else if p
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
            {
                out.push(p);
            }
        }
    }
}
