//! Pure-Rust retail `.ovl` overlay definition parser (`Overlays_Load` and
//! `FileList_ReadLine` in `src/engine/clusters.cpp:1060-1253, 1501-1537`).

use std::fmt;

use openkor_vfs::{Vfs, VfsError};

use crate::cp1251::decode_cp1251;
use crate::scene_res::TokenCursor;

/// Typed errors returned while parsing an `.ovl` overlay definition file.
#[derive(Debug)]
pub enum OvlError {
    Vfs(VfsError),
    MissingBlockName {
        kind: &'static str,
        line: usize,
    },
    UnexpectedEofInBlock {
        kind: &'static str,
        name: String,
    },
    InvalidEntry {
        kind: &'static str,
        name: String,
        entry: String,
        line: usize,
    },
}

impl fmt::Display for OvlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "VFS error reading .ovl: {e}"),
            Self::MissingBlockName { kind, line } => {
                write!(f, "missing {kind} name in .ovl at line {line}")
            }
            Self::UnexpectedEofInBlock { kind, name } => {
                write!(f, "unexpected EOF before END in {kind} {name:?}")
            }
            Self::InvalidEntry {
                kind,
                name,
                entry,
                line,
            } => write!(
                f,
                "invalid entry {entry:?} in {kind} {name:?} at line {line}"
            ),
        }
    }
}

impl std::error::Error for OvlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(e) => Some(e),
            _ => None,
        }
    }
}

impl From<VfsError> for OvlError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

/// Complete parsed `.ovl` overlay definition.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OvlFile {
    pub clusters: Vec<OvlCluster>,
    pub overlays: Vec<OvlOverlay>,
    pub rooms: Vec<OvlRoom>,
}

/// `CLUSTER <name> ... END` resource group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OvlCluster {
    pub name: String,
    pub images: Vec<String>,
    pub masks: Vec<String>,
    pub sounds: Vec<String>,
    pub sub_clusters: Vec<String>,
}

/// `OVERLAY [name] ... END` overlay set (unnamed overlays have `name == ""`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OvlOverlay {
    pub name: String,
    pub clusters: Vec<String>,
}

/// `ROOM <name> ... END` room binding descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OvlRoom {
    pub name: String,
    pub backdrop_image: Option<String>,
    pub cluster: Option<String>,
    pub palettes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryClass {
    End,
    Image,
    Mask,
    Sound,
    ClusterRef,
    Palette,
    Unknown,
}

fn classify_entry(tok: &str) -> EntryClass {
    if tok == "END" {
        return EntryClass::End;
    }
    let Some(dot) = tok.rfind('.') else {
        return EntryClass::ClusterRef;
    };
    if dot == 0 {
        return EntryClass::ClusterRef;
    }
    // Exact case-sensitive extension match matching `FileList_ReadLine` (`clusters.cpp:1530-1536`).
    match &tok[dot + 1..] {
        "txr" | "tga" => EntryClass::Image,
        "msk" => EntryClass::Mask,
        "wav" => EntryClass::Sound,
        "plm" => EntryClass::Palette,
        _ => EntryClass::Unknown,
    }
}

/// Loads and parses an `.ovl` overlay definition file through [`Vfs`].
pub fn load_ovl(vfs: &dyn Vfs, path: &str) -> Result<OvlFile, OvlError> {
    let bytes = vfs.read(path)?;
    parse_ovl(&bytes)
}

/// Parses an `.ovl` overlay definition file from raw bytes.
pub fn parse_ovl(bytes: &[u8]) -> Result<OvlFile, OvlError> {
    let mut out = OvlFile::default();
    let lines: Vec<&[u8]> = bytes
        .split(|&b| b == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
        .collect();
    let mut idx = 0usize;

    while idx < lines.len() {
        let line_no = idx + 1;
        let line = lines[idx];
        idx += 1;

        let mut tc = TokenCursor::new(line);
        let Some(kw_bytes) = tc.next_token() else {
            continue;
        };
        let kw = decode_cp1251(kw_bytes);

        match kw.as_str() {
            "CLUSTER" => {
                let name =
                    tc.next_token()
                        .map(decode_cp1251)
                        .ok_or(OvlError::MissingBlockName {
                            kind: "CLUSTER",
                            line: line_no,
                        })?;
                let mut images = Vec::new();
                let mut masks = Vec::new();
                let mut sounds = Vec::new();
                let mut sub_clusters = Vec::new();
                let mut closed = false;

                while idx < lines.len() {
                    let cur_line = idx + 1;
                    let mut lc = TokenCursor::new(lines[idx]);
                    idx += 1;
                    let Some(tok_b) = lc.next_token() else {
                        continue;
                    };
                    let tok = decode_cp1251(tok_b);
                    match classify_entry(&tok) {
                        EntryClass::End => {
                            closed = true;
                            break;
                        }
                        EntryClass::Image => images.push(tok),
                        EntryClass::Mask => masks.push(tok),
                        EntryClass::Sound => sounds.push(tok),
                        EntryClass::ClusterRef => sub_clusters.push(tok),
                        EntryClass::Palette | EntryClass::Unknown => {
                            return Err(OvlError::InvalidEntry {
                                kind: "CLUSTER",
                                name,
                                entry: tok,
                                line: cur_line,
                            });
                        }
                    }
                }
                if !closed {
                    return Err(OvlError::UnexpectedEofInBlock {
                        kind: "CLUSTER",
                        name,
                    });
                }
                out.clusters.push(OvlCluster {
                    name,
                    images,
                    masks,
                    sounds,
                    sub_clusters,
                });
            }
            "OVERLAY" => {
                let name = tc.next_token().map(decode_cp1251).unwrap_or_default();
                let mut clusters = Vec::new();
                let mut closed = false;

                while idx < lines.len() {
                    let cur_line = idx + 1;
                    let mut lc = TokenCursor::new(lines[idx]);
                    idx += 1;
                    let Some(tok_b) = lc.next_token() else {
                        continue;
                    };
                    let tok = decode_cp1251(tok_b);
                    match classify_entry(&tok) {
                        EntryClass::End => {
                            closed = true;
                            break;
                        }
                        EntryClass::ClusterRef => clusters.push(tok),
                        _ => {
                            return Err(OvlError::InvalidEntry {
                                kind: "OVERLAY",
                                name,
                                entry: tok,
                                line: cur_line,
                            });
                        }
                    }
                }
                if !closed {
                    return Err(OvlError::UnexpectedEofInBlock {
                        kind: "OVERLAY",
                        name,
                    });
                }
                out.overlays.push(OvlOverlay { name, clusters });
            }
            "ROOM" => {
                let name =
                    tc.next_token()
                        .map(decode_cp1251)
                        .ok_or(OvlError::MissingBlockName {
                            kind: "ROOM",
                            line: line_no,
                        })?;
                let mut backdrop_image = None;
                let mut cluster = None;
                let mut palettes = Vec::new();
                let mut closed = false;

                while idx < lines.len() {
                    let cur_line = idx + 1;
                    let mut lc = TokenCursor::new(lines[idx]);
                    idx += 1;
                    let Some(tok_b) = lc.next_token() else {
                        continue;
                    };
                    let tok = decode_cp1251(tok_b);
                    match classify_entry(&tok) {
                        EntryClass::End => {
                            closed = true;
                            break;
                        }
                        EntryClass::Image => backdrop_image = Some(tok),
                        EntryClass::ClusterRef => cluster = Some(tok),
                        EntryClass::Palette => palettes.push(tok),
                        EntryClass::Mask | EntryClass::Sound | EntryClass::Unknown => {
                            return Err(OvlError::InvalidEntry {
                                kind: "ROOM",
                                name,
                                entry: tok,
                                line: cur_line,
                            });
                        }
                    }
                }
                if !closed {
                    return Err(OvlError::UnexpectedEofInBlock { kind: "ROOM", name });
                }
                out.rooms.push(OvlRoom {
                    name,
                    backdrop_image,
                    cluster,
                    palettes,
                });
            }
            _ => {}
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn synthetic_cluster_overlay_room_and_errors() {
        let src = b"\
CLUSTER cl_a\r\n\
tex1.txr\r\n\
tex2.tga\r\n\
mask1.msk\r\n\
snd1.wav\r\n\
nested_cl\r\n\
END\r\n\
\r\n\
OVERLAY\r\n\
cl_a\r\n\
END\r\n\
\r\n\
OVERLAY ov_named\r\n\
cl_a\r\n\
END\r\n\
\r\n\
ROOM room_01\r\n\
null.txr\r\n\
cl_a\r\n\
day.plm\r\n\
night.plm\r\n\
END\r\n";
        let ovl = parse_ovl(src).expect("parse synthetic ovl");
        assert_eq!(ovl.clusters.len(), 1);
        assert_eq!(ovl.clusters[0].images, vec!["tex1.txr", "tex2.tga"]);
        assert_eq!(ovl.clusters[0].masks, vec!["mask1.msk"]);
        assert_eq!(ovl.clusters[0].sounds, vec!["snd1.wav"]);
        assert_eq!(ovl.clusters[0].sub_clusters, vec!["nested_cl"]);
        assert_eq!(ovl.overlays.len(), 2);
        assert_eq!(ovl.overlays[0].name, "");
        assert_eq!(ovl.overlays[1].name, "ov_named");
        assert_eq!(ovl.rooms.len(), 1);
        assert_eq!(ovl.rooms[0].backdrop_image.as_deref(), Some("null.txr"));
        assert_eq!(ovl.rooms[0].cluster.as_deref(), Some("cl_a"));
        assert_eq!(ovl.rooms[0].palettes, vec!["day.plm", "night.plm"]);

        // Case-sensitive extension check (`.TXR` rejected per `FileList_ReadLine`)
        assert!(matches!(
            parse_ovl(b"CLUSTER c\nFOO.TXR\nEND\n"),
            Err(OvlError::InvalidEntry { .. })
        ));
        // Missing END
        assert!(matches!(
            parse_ovl(b"CLUSTER c\na.txr\n"),
            Err(OvlError::UnexpectedEofInBlock { .. })
        ));
    }

    #[test]
    fn retail_ovl_corpus_all_files_parse_cleanly() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.is_dir() {
            return;
        }
        let mut files = Vec::new();
        crate::collect_ext(&game_dir, "ovl", &mut files);
        files.sort();
        assert!(
            files.len() >= 11,
            "expected at least 11 retail .ovl files, found {}",
            files.len()
        );
        for path in &files {
            let data = std::fs::read(path).expect("read retail .ovl");
            let parsed = parse_ovl(&data)
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            assert!(
                !parsed.clusters.is_empty()
                    || !parsed.overlays.is_empty()
                    || !parsed.rooms.is_empty(),
                "empty parse for {}",
                path.display()
            );
        }
    }
}
