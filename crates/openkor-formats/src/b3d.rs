//! Pure-Rust binary `.b3d` scene archive parser for retail Hard Truck 2.
//!
//! Mirrors `Cluster_ReadFile` (`src/engine/clusters.cpp`), `Scene_ReadNode`,
//! `Scene_ReadChildren`, `Shape_ReadData`, `Portal_Read`, `Light_Read`,
//! `Light_ReadOld`, `AnimNode_Load`, `AnimNode1_Load`, `Mesh_Read`
//! (`src/engine/scene.cpp`), and `Face_Read`, `FlatFace_Read`, `Polygon_Read`
//! (`src/engine/framework.cpp`).
//!
//! All on-disk strings are decoded from Windows-1251 to UTF-8 at parse time.
//! Geometry fields are kept as raw POD arrays (`[f32; 3]`, `[f32; 4]`,
//! `[f32; 12]`) so `openkor-formats` remains lossless and math-free; derived
//! planes, centroids, and portal quads are computed in `openkor-scene`.

use std::fmt;

use openkor_vfs::{Vfs, VfsError};

use crate::cp1251::decode_cp1251;
use crate::wire::{LeReader, WireError};

const B3D_MAGIC: [u8; 4] = *b"b3d\0";
const TAG_STREAM_BEGIN: i32 = 111;
const TAG_STREAM_END: i32 = 222;
const TAG_NODE_BEGIN: i32 = 333;
const TAG_SLOT_NEXT: i32 = 444;
const TAG_NODE_END: i32 = 555;

/// Conservative maximum nesting depth preventing stack overflow on hostile input.
const MAX_NODE_DEPTH: usize = 128;

/// Typed errors returned while parsing a `.b3d` scene archive.
#[derive(Debug)]
pub enum B3dError {
    Vfs(VfsError),
    Wire(WireError),
    InvalidMagic([u8; 4]),
    InvalidOffset {
        field: &'static str,
        offset: i32,
    },
    InvalidCount {
        field: &'static str,
        count: i32,
    },
    UnexpectedTag {
        expected: &'static str,
        actual: i32,
        offset: usize,
    },
    UnknownNodeKind {
        kind: u32,
        offset: usize,
    },
    TopLevelOnlyNodeInChild {
        kind: u32,
        offset: usize,
    },
    ChildCountMismatch {
        remaining: i32,
        offset: usize,
    },
    MaxDepthExceeded {
        depth: usize,
        offset: usize,
    },
}

impl fmt::Display for B3dError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "VFS error reading .b3d: {e}"),
            Self::Wire(e) => write!(f, "wire decode error in .b3d: {e}"),
            Self::InvalidMagic(m) => write!(f, "invalid .b3d magic: {m:?}"),
            Self::InvalidOffset { field, offset } => {
                write!(f, "invalid .b3d offset for {field}: {offset}")
            }
            Self::InvalidCount { field, count } => {
                write!(f, "invalid .b3d count for {field}: {count}")
            }
            Self::UnexpectedTag {
                expected,
                actual,
                offset,
            } => write!(
                f,
                "unexpected .b3d tag at byte {offset}: expected {expected}, got {actual}"
            ),
            Self::UnknownNodeKind { kind, offset } => {
                write!(f, "unknown .b3d node kind {kind} at byte {offset}")
            }
            Self::TopLevelOnlyNodeInChild { kind, offset } => {
                write!(
                    f,
                    "top-level-only .b3d node kind {kind} inside child slot at byte {offset}"
                )
            }
            Self::ChildCountMismatch { remaining, offset } => {
                write!(
                    f,
                    ".b3d child count mismatch at byte {offset}: {remaining} records remaining"
                )
            }
            Self::MaxDepthExceeded { depth, offset } => {
                write!(
                    f,
                    ".b3d max recursion depth {depth} exceeded at byte {offset}"
                )
            }
        }
    }
}

impl std::error::Error for B3dError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(e) => Some(e),
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

impl From<VfsError> for B3dError {
    fn from(e: VfsError) -> Self {
        Self::Vfs(e)
    }
}

impl From<WireError> for B3dError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

/// Parsed `.b3d` header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct B3dHeader {
    pub file_size: i32,
    pub mat_off_dwords: i32,
    pub mat_size: i32,
    pub node_off_dwords: i32,
    pub node_size: i32,
}

/// Complete parsed `.b3d` scene archive.
#[derive(Debug, Clone, PartialEq)]
pub struct B3dFile {
    pub header: B3dHeader,
    pub materials: Vec<String>,
    pub groups: Vec<B3dClusterGroup>,
    pub nodes: Vec<B3dNode>,
}

/// Top-level cluster group header (node kind `1`, `Cluster_ReadNames`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct B3dClusterGroup {
    pub name: String,
    pub name_a: String,
    pub name_b: String,
    pub target_room: Option<String>,
    pub target_obj: Option<String>,
}

/// `Ints3_Read` payload attached to triggers and callback nodes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct B3dInts3 {
    pub a: i32,
    pub b: i32,
    pub values: Vec<i32>,
}

/// Raw collision/trigger shape (`Shape_ReadData`, kinds `0..=7`).
#[derive(Debug, Clone, PartialEq)]
pub enum B3dShape {
    /// Kind 0: point/everywhere trigger (no extra payload).
    Point,
    /// Kind 1: inside sphere (`[cx, cy, cz, radius]`).
    SphereInside([f32; 4]),
    /// Kind 2: outside sphere (`[cx, cy, cz, radius]`).
    SphereOutside([f32; 4]),
    /// Kind 3: inside cylinder (note on-disk order: `half_length` first, then `radius`).
    CylinderInside {
        origin: [f32; 3],
        axis: [f32; 3],
        radius: f32,
        half_length: f32,
    },
    /// Kind 4: outside cylinder (on-disk order: `half_length` first, then `radius`).
    CylinderOutside {
        origin: [f32; 3],
        axis: [f32; 3],
        radius: f32,
        half_length: f32,
    },
    /// Kind 5: half-space plane (`[nx, ny, nz, d]`).
    Plane([f32; 4]),
    /// Kind 6: list of raw polygon vertex loops (`Polygon_Read`).
    Polygons(Vec<Vec<[f32; 3]>>),
    /// Kind 7: polyline chain of vertical walls (`count` × `[x, y, z]`).
    WallChain(Vec<[f32; 3]>),
}

impl B3dShape {
    /// Returns the numeric retail `SceShape::kind` discriminant (`0..=7`).
    #[must_use]
    pub const fn kind_code(&self) -> u32 {
        match self {
            Self::Point => 0,
            Self::SphereInside(_) => 1,
            Self::SphereOutside(_) => 2,
            Self::CylinderInside { .. } => 3,
            Self::CylinderOutside { .. } => 4,
            Self::Plane(_) => 5,
            Self::Polygons(_) => 6,
            Self::WallChain(_) => 7,
        }
    }
}

/// Per-vertex normal or scalar shading value in a vertex block (`6`/`7`/`36`/`37`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum B3dVertexAttr {
    None,
    Normal([f32; 3]),
    Intensity(f32),
}

/// One vertex record from `AnimNode_Load` / `AnimNode1_Load`.
#[derive(Debug, Clone, PartialEq)]
pub struct B3dVertexKey {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub extra_uvs: Vec<[f32; 2]>,
    pub attr: B3dVertexAttr,
}

/// Per-vertex payload in `Face_Read`.
#[derive(Debug, Clone, PartialEq)]
pub struct B3dFaceVertex {
    pub index: u32,
    pub uvs: Vec<[f32; 2]>,
    pub normal: Option<[f32; 3]>,
    pub intensity: Option<f32>,
}

/// Polygon face decoded by `Face_Read` (`src/engine/framework.cpp:5333`).
#[derive(Debug, Clone, PartialEq)]
pub struct B3dPolyFace {
    /// Post-XOR flags (`raw_flags ^ 1`), matching `CluMeshBuild::flagsWord`.
    pub flags: u32,
    pub tex_sets: u16,
    pub intensity: f32,
    pub mat_idx: i32,
    pub aux_idx: i32,
    pub vertices: Vec<B3dFaceVertex>,
}

/// Indexed triangle record decoded by `Mesh_Read` when `mesh_kind == 3` (`WireB3dTriFace`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct B3dTriFace {
    pub flags: u32,
    pub tex_scale: f32,
    pub mat_idx: i32,
    pub aux_idx: i32,
    pub vert_count: i32,
    pub indices: [i32; 3],
}

/// Mesh geometry payload (node kinds `8` and `35`).
#[derive(Debug, Clone, PartialEq)]
pub enum B3dMeshFaces {
    Polygons(Vec<B3dPolyFace>),
    Triangles(Vec<B3dTriFace>),
}

/// Flat-face record decoded by `FlatFace_Read` (node kind `28`).
#[derive(Debug, Clone, PartialEq)]
pub struct B3dFlatFace {
    /// Raw flags (NOT XORed with `1`, unlike `Face_Read`).
    pub flags: u32,
    pub tex_sets: u16,
    pub mat_idx: i32,
    pub aux_idx: i32,
    pub xy: Vec<[f32; 2]>,
    pub uvs: Vec<Vec<[f32; 2]>>,
}

/// Light type discriminant (`0..=3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum B3dLightKind {
    Ambient = 0,
    Directional = 1,
    Point = 2,
    Spot = 3,
}

/// One node in the parsed `.b3d` hierarchy.
#[derive(Debug, Clone, PartialEq)]
pub struct B3dNode {
    pub name: String,
    pub raw_kind: u32,
    pub sphere: [f32; 4],
    pub data: B3dNodeData,
    pub slots: Vec<Vec<B3dNode>>,
}

/// Typed payload for every valid `.b3d` node kind (`2..=41` excluding `32`, `38`).
#[derive(Debug, Clone, PartialEq)]
pub enum B3dNodeData {
    /// Kind `2`: BSP plane-order split (3 slots; slot 1 is skipped in stream).
    PlaneOrder { plane: [f32; 4] },
    /// Kind `3`: sorted group (1 slot).
    SortedGroup,
    /// Kind `4`: transform group (1 slot).
    TransformGroup { world_ref: String, hit_ref: String },
    /// Kind `5` (non-`env`/`lamp`): named group (1 slot).
    NamedGroup { target_ref: String },
    /// Kinds `6` / `36`: vertex block with 2 references (`AnimNode_Load`, 1 slot).
    VertexGroup2 {
        world_ref: String,
        hit_ref: String,
        vertex_kind: u8,
        extra_uv_count: u8,
        vertices: Vec<B3dVertexKey>,
    },
    /// Kinds `7` / `37`: vertex block with 1 reference (`AnimNode1_Load`, 1 slot).
    VertexGroup1 {
        hit_ref: String,
        vertex_kind: u8,
        extra_uv_count: u8,
        vertices: Vec<B3dVertexKey>,
    },
    /// Kinds `8` / `35`: mesh leaf (`Mesh_Read`).
    Mesh {
        mesh_kind: u16,
        mat_idx: i32,
        faces: B3dMeshFaces,
    },
    /// Kinds `9`, `10`, `11`, `22`: volume split node (2 slots).
    VolumeSplit { shape: B3dShape },
    /// Kinds `12..=17`, `20`, `23`: collision/trigger/way leaf.
    Trigger { shape: B3dShape, info: B3dInts3 },
    /// Kind `18`: instanced object reference.
    Instance {
        transform_ref: String,
        target_ref: String,
    },
    /// Kind `19`: room container (1 slot).
    Room,
    /// Kind `21`: switch node (`slot_count` slots).
    Switch {
        initial_index: i32,
        refer_target: Option<String>,
    },
    /// Kind `24`: 3x4 affine transform matrix node (1 slot).
    Matrix { mat: [f32; 12], mode_flag: i32 },
    /// Kind `25`: 3D sound source leaf.
    SoundSource {
        pitch_bits: i32,
        sound_kind: i32,
        i56: i32,
        sound_name: String,
        pos: [f32; 3],
        axis: [f32; 3],
        angle_lo: f32,
        angle_hi: f32,
        dist_lo: f32,
        dist_hi: f32,
        volume: f32,
    },
    /// Kind `26`: midpoint bounding group (1 slot).
    MidGroup {
        v1: [f32; 3],
        v2: [f32; 3],
        v3: [f32; 3],
    },
    /// Kind `27`: billboard leaf.
    Billboard {
        mode: u8,
        align: i32,
        pos: [f32; 3],
        image_idx: i32,
    },
    /// Kind `28`: flat-face chain leaf (`FlatFace_Read`).
    FlatFaceChain {
        pos: [f32; 3],
        faces: Vec<B3dFlatFace>,
    },
    /// Kind `29`: multi-level LOD switch (`dists.len()` slots).
    Lod {
        mode: u8,
        fade: bool,
        center_radius: [f32; 4],
        dists: Vec<f32>,
    },
    /// Kind `30`: room portal / mirror leaf (`Portal_Read`).
    Portal {
        target_room: Option<String>,
        target_obj: String,
        mirror: bool,
        corner_a: [f32; 3],
        corner_b: [f32; 3],
    },
    /// Kind `31`: sprite LOD leaf.
    SpriteLod {
        pos4: [f32; 4],
        mode: u8,
        align: i32,
        draw_pos: [f32; 3],
        levels: Vec<(f32, i32)>,
    },
    /// Kind `33` (and kind `5` `"lamp*"` legacy form): light node (1 slot).
    Light {
        i136: i32,
        /// `true` when light is disabled (`SceLightNode::i140 != 0` skips light in `Sce_5f3920`).
        disabled: bool,
        light_kind: B3dLightKind,
        pos: [f32; 3],
        dir: [f32; 3],
        color: [f32; 4],
        cone_inner: f32,
        cone_outer: f32,
        extra: [f32; 3],
        legacy_lamp: bool,
    },
    /// Kind `34`: point cloud leaf.
    PointCloud { points: Vec<([f32; 3], i32)> },
    /// Kind `39` (and kind `5` `"env*"` legacy form): environment fog node (1 slot).
    EnvFog {
        d56: f64,
        d64: f64,
        d72: f64,
        i96: i32,
    },
    /// Kind `40`: callback / terrain hook (`Sce_Load5f3620`, e.g. `$$CollisionOfTerrain`).
    Callback {
        event_fn: Option<String>,
        target: Option<String>,
        test_fn: String,
        info: B3dInts3,
    },
    /// Kind `41`: room with environment reflection parameters (1 slot).
    EnvRoom {
        params: [f64; 4],
        mat_table: Vec<i32>,
    },
}

/// Loads and parses a `.b3d` scene archive through [`Vfs`].
pub fn load_b3d(vfs: &dyn Vfs, path: &str) -> Result<B3dFile, B3dError> {
    let bytes = vfs.read(path)?;
    parse_b3d(&bytes)
}

/// Parses a retail `.b3d` binary scene archive from raw bytes.
pub fn parse_b3d(bytes: &[u8]) -> Result<B3dFile, B3dError> {
    let mut r = LeReader::new(bytes);
    let magic = r.read_array::<4>()?;
    if magic != B3D_MAGIC {
        return Err(B3dError::InvalidMagic(magic));
    }
    let header = B3dHeader {
        file_size: r.read_i32()?,
        mat_off_dwords: r.read_i32()?,
        mat_size: r.read_i32()?,
        node_off_dwords: r.read_i32()?,
        node_size: r.read_i32()?,
    };

    let materials = if header.mat_off_dwords != 0 {
        let off = dword_offset("mat_off_dwords", header.mat_off_dwords, bytes.len())?;
        let mut mr = LeReader::new(&bytes[off..]);
        let count = checked_count("materials", mr.read_i32()?, mr.remaining(), 32)?;
        let mut mats = Vec::with_capacity(count);
        for _ in 0..count {
            mats.push(read_name32(&mut mr)?);
        }
        mats
    } else {
        Vec::new()
    };

    let mut groups = Vec::new();
    let mut nodes = Vec::new();

    if header.node_off_dwords != 0 {
        let off = dword_offset("node_off_dwords", header.node_off_dwords, bytes.len())?;
        let mut nr = LeReader::new(&bytes[off..]);
        let begin_tag = nr.read_i32()?;
        if begin_tag != TAG_STREAM_BEGIN {
            return Err(B3dError::UnexpectedTag {
                expected: "111 (stream begin)",
                actual: begin_tag,
                offset: off + nr.position() - 4,
            });
        }
        loop {
            let tag = nr.read_i32()?;
            match tag {
                TAG_SLOT_NEXT => continue,
                TAG_STREAM_END => break,
                TAG_NODE_BEGIN => {
                    match read_node(&mut nr, off, 0, true)? {
                        TopOrChild::Skip44 => {}
                        TopOrChild::ClusterGroup(g) => groups.push(g),
                        TopOrChild::Node(n) => nodes.push(n),
                    }
                    let end_tag = nr.read_i32()?;
                    if end_tag != TAG_NODE_END {
                        return Err(B3dError::UnexpectedTag {
                            expected: "555 (node end)",
                            actual: end_tag,
                            offset: off + nr.position() - 4,
                        });
                    }
                }
                other => {
                    return Err(B3dError::UnexpectedTag {
                        expected: "333/444/222",
                        actual: other,
                        offset: off + nr.position() - 4,
                    });
                }
            }
        }
    }

    Ok(B3dFile {
        header,
        materials,
        groups,
        nodes,
    })
}

enum TopOrChild {
    Skip44,
    ClusterGroup(B3dClusterGroup),
    Node(B3dNode),
}

fn dword_offset(field: &'static str, dwords: i32, file_len: usize) -> Result<usize, B3dError> {
    if dwords < 0 {
        return Err(B3dError::InvalidOffset {
            field,
            offset: dwords,
        });
    }
    let byte_off = (dwords as usize)
        .checked_mul(4)
        .ok_or(B3dError::InvalidOffset {
            field,
            offset: dwords,
        })?;
    if byte_off > file_len {
        return Err(B3dError::InvalidOffset {
            field,
            offset: dwords,
        });
    }
    Ok(byte_off)
}

fn checked_count(
    field: &'static str,
    raw: i32,
    remaining: usize,
    min_elem_bytes: usize,
) -> Result<usize, B3dError> {
    if raw < 0 {
        return Err(B3dError::InvalidCount { field, count: raw });
    }
    let count = raw as usize;
    if min_elem_bytes > 0 && count > remaining / min_elem_bytes {
        return Err(B3dError::InvalidCount { field, count: raw });
    }
    Ok(count)
}

fn decode_cstr32(raw: [u8; 32]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    decode_cp1251(&raw[..end])
}

fn read_name32(r: &mut LeReader<'_>) -> Result<String, B3dError> {
    Ok(decode_cstr32(r.read_array::<32>()?))
}

fn read_ints3(r: &mut LeReader<'_>) -> Result<B3dInts3, B3dError> {
    let a = r.read_i32()?;
    let b = r.read_i32()?;
    let count = checked_count("ints3", r.read_i32()?, r.remaining(), 4)?;
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        values.push(r.read_i32()?);
    }
    Ok(B3dInts3 { a, b, values })
}

fn read_shape(
    r: &mut LeReader<'_>,
    vol_kind: u32,
    wall_count: Option<i32>,
) -> Result<B3dShape, B3dError> {
    match vol_kind {
        0 => Ok(B3dShape::Point),
        1 => Ok(B3dShape::SphereInside(r.read_f32_array::<4>()?)),
        2 => Ok(B3dShape::SphereOutside(r.read_f32_array::<4>()?)),
        3 | 4 => {
            // `Fw_Read5e5720`: on-disk order is origin, axis, half_length (+28), radius (+24).
            let origin = r.read_f32_array::<3>()?;
            let axis = r.read_f32_array::<3>()?;
            let half_length = r.read_f32()?;
            let radius = r.read_f32()?;
            if vol_kind == 3 {
                Ok(B3dShape::CylinderInside {
                    origin,
                    axis,
                    radius,
                    half_length,
                })
            } else {
                Ok(B3dShape::CylinderOutside {
                    origin,
                    axis,
                    radius,
                    half_length,
                })
            }
        }
        5 => Ok(B3dShape::Plane(r.read_f32_array::<4>()?)),
        6 => {
            let poly_count = checked_count("shape_polygons", r.read_i32()?, r.remaining(), 4)?;
            let mut polys = Vec::with_capacity(poly_count);
            for _ in 0..poly_count {
                let raw_verts = r.read_i32()?;
                let vcount = checked_count("polygon_verts", raw_verts, r.remaining(), 12)?;
                let mut verts = Vec::with_capacity(vcount);
                for _ in 0..vcount {
                    verts.push(r.read_f32_array::<3>()?);
                }
                polys.push(verts);
            }
            Ok(B3dShape::Polygons(polys))
        }
        7 => {
            let raw_cnt = wall_count.unwrap_or(0);
            let cnt = checked_count("wall_chain", raw_cnt, r.remaining(), 12)?;
            let mut pts = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                pts.push(r.read_f32_array::<3>()?);
            }
            Ok(B3dShape::WallChain(pts))
        }
        other => Err(B3dError::UnknownNodeKind {
            kind: other,
            offset: r.position(),
        }),
    }
}

fn read_vertex_keys(
    r: &mut LeReader<'_>,
    has_key_kind_field: bool,
) -> Result<(u8, u8, Vec<B3dVertexKey>), B3dError> {
    let raw_key_kind = if has_key_kind_field { r.read_i32()? } else { 0 };
    let raw_extra_uvs = raw_key_kind >> 8;
    if !(0..=255).contains(&raw_extra_uvs) {
        return Err(B3dError::InvalidCount {
            field: "vertex_extra_uvs",
            count: raw_extra_uvs,
        });
    }
    let extra_uvs = raw_extra_uvs as usize;
    let vertex_kind = (raw_key_kind & 0xFF) as u8;
    let extra_attr_bytes = match vertex_kind {
        1 | 2 => 12usize,
        3 => 4usize,
        _ => 0usize,
    };
    let per_vert_bytes = 20usize
        .saturating_add(extra_uvs.saturating_mul(8))
        .saturating_add(extra_attr_bytes);
    let n = checked_count("vertex_keys", r.read_i32()?, r.remaining(), per_vert_bytes)?;
    let mut keys = Vec::with_capacity(n);
    for _ in 0..n {
        let pos = r.read_f32_array::<3>()?;
        let uv = r.read_f32_array::<2>()?;
        let mut euv = Vec::with_capacity(extra_uvs);
        for _ in 0..extra_uvs {
            euv.push(r.read_f32_array::<2>()?);
        }
        let attr = match vertex_kind {
            1 | 2 => B3dVertexAttr::Normal(r.read_f32_array::<3>()?),
            3 => B3dVertexAttr::Intensity(r.read_f32()?),
            _ => B3dVertexAttr::None,
        };
        keys.push(B3dVertexKey {
            pos,
            uv,
            extra_uvs: euv,
            attr,
        });
    }
    Ok((vertex_kind, extra_uvs as u8, keys))
}

fn read_poly_face(r: &mut LeReader<'_>) -> Result<B3dPolyFace, B3dError> {
    let raw_flags = r.read_u32()?;
    let intensity = r.read_f32()?;
    let mat_idx = r.read_i32()?;
    let aux_idx = r.read_i32()?;
    let raw_vcount = r.read_i32()?;

    let fl = raw_flags ^ 1;
    let has_uv = (fl & 2) != 0;
    let tex_sets_raw = ((fl >> 8) & 0xFF) as u8;
    let uv_pairs = if has_uv {
        usize::from(tex_sets_raw) + 1
    } else {
        0
    };
    let has_normal = (fl & 16) != 0 && (fl & 32) != 0 && (fl & 1) != 0;
    let has_intensity = (fl & 16) != 0 && (fl & 32) != 0 && (fl & 1) == 0;
    let per_vert_bytes = 4usize
        + uv_pairs * 8
        + if has_normal {
            12
        } else if has_intensity {
            4
        } else {
            0
        };
    let vcount = checked_count("face_verts", raw_vcount, r.remaining(), per_vert_bytes)?;
    let mut vertices = Vec::with_capacity(vcount);
    for _ in 0..vcount {
        let raw_index = r.read_i32()?;
        if raw_index < 0 {
            return Err(B3dError::InvalidCount {
                field: "face_vertex_index",
                count: raw_index,
            });
        }
        let index = raw_index as u32;
        let mut uvs = Vec::with_capacity(uv_pairs);
        for _ in 0..uv_pairs {
            uvs.push(r.read_f32_array::<2>()?);
        }
        let normal = if has_normal {
            Some(r.read_f32_array::<3>()?)
        } else {
            None
        };
        let v_intensity = if has_intensity {
            Some(r.read_f32()?)
        } else {
            None
        };
        vertices.push(B3dFaceVertex {
            index,
            uvs,
            normal,
            intensity: v_intensity,
        });
    }
    Ok(B3dPolyFace {
        flags: fl,
        tex_sets: if has_uv {
            u16::from(tex_sets_raw) + 1
        } else {
            u16::from(tex_sets_raw)
        },
        intensity,
        mat_idx,
        aux_idx,
        vertices,
    })
}

fn read_flat_face(r: &mut LeReader<'_>) -> Result<B3dFlatFace, B3dError> {
    let raw_flags = r.read_u32()?;
    let _skip = r.read_f32()?;
    let mat_idx = r.read_i32()?;
    let aux_idx = r.read_i32()?;
    let raw_vcount = r.read_i32()?;

    let has_uv = (raw_flags & 2) != 0;
    let tex_sets_raw = ((raw_flags >> 8) & 0xFF) as u8;
    let uv_pairs = if has_uv {
        usize::from(tex_sets_raw) + 1
    } else {
        0
    };
    let per_vert_bytes = 8usize + uv_pairs * 8;
    let vcount = checked_count("flat_face_verts", raw_vcount, r.remaining(), per_vert_bytes)?;
    let mut xy = Vec::with_capacity(vcount);
    let mut uvs = Vec::with_capacity(if has_uv { vcount } else { 0 });
    for _ in 0..vcount {
        xy.push(r.read_f32_array::<2>()?);
        if has_uv {
            let mut v_uvs = Vec::with_capacity(uv_pairs);
            for _ in 0..uv_pairs {
                v_uvs.push(r.read_f32_array::<2>()?);
            }
            uvs.push(v_uvs);
        }
    }
    Ok(B3dFlatFace {
        flags: raw_flags,
        tex_sets: if has_uv {
            u16::from(tex_sets_raw) + 1
        } else {
            u16::from(tex_sets_raw)
        },
        mat_idx,
        aux_idx,
        xy,
        uvs,
    })
}

fn read_children(
    r: &mut LeReader<'_>,
    base_off: usize,
    depth: usize,
    slot_count: usize,
    skip_slot_1: bool,
) -> Result<Vec<Vec<B3dNode>>, B3dError> {
    if depth >= MAX_NODE_DEPTH {
        return Err(B3dError::MaxDepthExceeded {
            depth,
            offset: base_off + r.position(),
        });
    }
    let mut remaining = r.read_i32()?;
    if remaining < 0 {
        return Err(B3dError::InvalidCount {
            field: "children",
            count: remaining,
        });
    }
    let mut slots = Vec::with_capacity(slot_count);
    for slot_idx in 0..slot_count {
        let mut children = Vec::new();
        if skip_slot_1 && slot_idx == 1 {
            slots.push(children);
            continue;
        }
        loop {
            if remaining == 0 && slot_idx == slot_count - 1 {
                break;
            }
            let tag = r.read_i32()?;
            if tag == TAG_SLOT_NEXT {
                break;
            }
            if tag != TAG_NODE_BEGIN {
                return Err(B3dError::UnexpectedTag {
                    expected: "333 (child node) or 444 (next slot)",
                    actual: tag,
                    offset: base_off + r.position() - 4,
                });
            }
            let child = match read_node(r, base_off, depth + 1, false)? {
                TopOrChild::Node(n) => n,
                TopOrChild::Skip44 | TopOrChild::ClusterGroup(_) => unreachable!(),
            };
            remaining -= 1;
            let end_tag = r.read_i32()?;
            if end_tag != TAG_NODE_END {
                return Err(B3dError::UnexpectedTag {
                    expected: "555 (child node end)",
                    actual: end_tag,
                    offset: base_off + r.position() - 4,
                });
            }
            children.push(child);
        }
        slots.push(children);
    }
    if remaining != 0 {
        return Err(B3dError::ChildCountMismatch {
            remaining,
            offset: base_off + r.position(),
        });
    }
    Ok(slots)
}

fn read_node(
    r: &mut LeReader<'_>,
    base_off: usize,
    depth: usize,
    allow_top_level_only: bool,
) -> Result<TopOrChild, B3dError> {
    let (mut res, child_spec) = read_node_payload(r, base_off, allow_top_level_only)?;
    if let (TopOrChild::Node(node), Some((slot_count, skip_slot_1))) = (&mut res, child_spec) {
        node.slots = read_children(r, base_off, depth, slot_count, skip_slot_1)?;
    }
    Ok(res)
}

#[inline(never)]
fn read_node_payload(
    r: &mut LeReader<'_>,
    base_off: usize,
    allow_top_level_only: bool,
) -> Result<(TopOrChild, Option<(usize, bool)>), B3dError> {
    let raw_name = r.read_array::<32>()?;
    let raw_name_end = raw_name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(raw_name.len());
    let name = decode_cp1251(&raw_name[..raw_name_end]);
    let kind_offset = base_off + r.position();
    let kind = r.read_u32()?;

    if kind == 0 {
        if !allow_top_level_only {
            return Err(B3dError::TopLevelOnlyNodeInChild {
                kind,
                offset: kind_offset,
            });
        }
        let _ = r.read_bytes(44)?;
        return Ok((TopOrChild::Skip44, None));
    }
    if kind == 1 {
        if !allow_top_level_only {
            return Err(B3dError::TopLevelOnlyNodeInChild {
                kind,
                offset: kind_offset,
            });
        }
        let name_a = read_name32(r)?;
        let name_b = read_name32(r)?;
        let (target_room, target_obj) = match name_b.find(':') {
            Some(idx) => (
                Some(name_b[..idx].to_owned()),
                Some(name_b[idx + 1..].to_owned()),
            ),
            None => (None, None),
        };
        return Ok((
            TopOrChild::ClusterGroup(B3dClusterGroup {
                name,
                name_a,
                name_b,
                target_room,
                target_obj,
            }),
            None,
        ));
    }

    let (sphere, data, child_spec) = match kind {
        2 => {
            let sphere = r.read_f32_array::<4>()?;
            let plane = r.read_f32_array::<4>()?;
            (sphere, B3dNodeData::PlaneOrder { plane }, Some((3, true)))
        }
        3 => {
            let sphere = r.read_f32_array::<4>()?;
            (sphere, B3dNodeData::SortedGroup, Some((1, false)))
        }
        4 => {
            let sphere = r.read_f32_array::<4>()?;
            let world_ref = read_name32(r)?;
            let hit_ref = read_name32(r)?;
            (
                sphere,
                B3dNodeData::TransformGroup { world_ref, hit_ref },
                Some((1, false)),
            )
        }
        5 => {
            let sphere = r.read_f32_array::<4>()?;
            if name.starts_with("env") {
                let text = read_name32(r)?;
                let mut toks = text.split([' ', '\t']).filter(|s| !s.is_empty());
                let d56 = toks
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(300.0);
                let d64 = toks
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(3000.0);
                let i96 = toks.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(8);
                let d72 = toks
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.3);
                (
                    sphere,
                    B3dNodeData::EnvFog { d56, d64, d72, i96 },
                    Some((1, false)),
                )
            } else if name.starts_with("lamp") {
                let kind_name = read_name32(r)?;
                let light_kind = match kind_name.as_str() {
                    "direction" | "direct" => B3dLightKind::Directional,
                    "position" => B3dLightKind::Point,
                    "spot" => B3dLightKind::Spot,
                    _ => B3dLightKind::Ambient,
                };
                let atten = if light_kind == B3dLightKind::Directional {
                    0.0
                } else {
                    let rad = f64::from(sphere[3]);
                    (1.0 / (rad * rad)) as f32
                };
                (
                    sphere,
                    B3dNodeData::Light {
                        i136: 0,
                        disabled: false,
                        light_kind,
                        pos: [sphere[0], sphere[1], sphere[2]],
                        dir: [0.0, 0.0, -1.0],
                        color: [1.0, 0.0, atten, 0.0],
                        cone_inner: f32::from_bits(0x3F49_0FDA),
                        cone_outer: 0.0,
                        extra: [0.0; 3],
                        legacy_lamp: true,
                    },
                    Some((1, false)),
                )
            } else {
                let target_ref = read_name32(r)?;
                (
                    sphere,
                    B3dNodeData::NamedGroup { target_ref },
                    Some((1, false)),
                )
            }
        }
        6 | 36 => {
            let sphere = r.read_f32_array::<4>()?;
            let world_ref = read_name32(r)?;
            let hit_ref = read_name32(r)?;
            let (vertex_kind, extra_uv_count, vertices) = read_vertex_keys(r, kind == 36)?;
            (
                sphere,
                B3dNodeData::VertexGroup2 {
                    world_ref,
                    hit_ref,
                    vertex_kind,
                    extra_uv_count,
                    vertices,
                },
                Some((1, false)),
            )
        }
        7 | 37 => {
            let sphere = r.read_f32_array::<4>()?;
            let hit_ref = read_name32(r)?;
            let (vertex_kind, extra_uv_count, vertices) = read_vertex_keys(r, kind == 37)?;
            (
                sphere,
                B3dNodeData::VertexGroup1 {
                    hit_ref,
                    vertex_kind,
                    extra_uv_count,
                    vertices,
                },
                Some((1, false)),
            )
        }
        8 | 35 => {
            let sphere = r.read_f32_array::<4>()?;
            let (mesh_kind, mat_idx) = if kind == 35 {
                let mk = (r.read_i32()? & 0xFFFF) as u16;
                let mi = r.read_i32()?;
                (mk, mi)
            } else {
                (0u16, 0i32)
            };
            let raw_face_count = r.read_i32()?;
            let faces = if mesh_kind == 3 {
                let count = checked_count("tri_faces", raw_face_count, r.remaining(), 32)?;
                let mut tris = Vec::with_capacity(count);
                for _ in 0..count {
                    tris.push(B3dTriFace {
                        flags: r.read_u32()?,
                        tex_scale: r.read_f32()?,
                        mat_idx: r.read_i32()?,
                        aux_idx: r.read_i32()?,
                        vert_count: r.read_i32()?,
                        indices: r.read_i32_array::<3>()?,
                    });
                }
                B3dMeshFaces::Triangles(tris)
            } else {
                let count = checked_count("poly_faces", raw_face_count, r.remaining(), 20)?;
                let mut polys = Vec::with_capacity(count);
                for _ in 0..count {
                    polys.push(read_poly_face(r)?);
                }
                B3dMeshFaces::Polygons(polys)
            };
            (
                sphere,
                B3dNodeData::Mesh {
                    mesh_kind,
                    mat_idx,
                    faces,
                },
                None,
            )
        }
        9 | 10 | 11 | 22 => {
            let vol_kind = match kind {
                9 | 22 => 5,
                10 => 1,
                11 => 3,
                _ => unreachable!(),
            };
            let sphere = r.read_f32_array::<4>()?;
            let shape = read_shape(r, vol_kind, None)?;
            (sphere, B3dNodeData::VolumeSplit { shape }, Some((2, false)))
        }
        12..=17 | 20 | 23 => {
            let vol_kind = match kind {
                12 => 5,
                13 => 0,
                14 => 1,
                15 => 2,
                16 => 3,
                17 => 4,
                20 => 7,
                23 => 6,
                _ => unreachable!(),
            };
            let (sphere, shape, info) = if vol_kind == 6 || vol_kind == 7 {
                let (sp, wall_cnt) = if vol_kind == 7 {
                    let sp = r.read_f32_array::<4>()?;
                    let cnt = r.read_i32()?;
                    (sp, Some(cnt))
                } else {
                    ([0.0; 4], None)
                };
                let info = read_ints3(r)?;
                let shape = read_shape(r, vol_kind, wall_cnt)?;
                (sp, shape, info)
            } else {
                let sp = r.read_f32_array::<4>()?;
                let shape = read_shape(r, vol_kind, None)?;
                let info = read_ints3(r)?;
                (sp, shape, info)
            };
            (sphere, B3dNodeData::Trigger { shape, info }, None)
        }
        18 => {
            let sphere = r.read_f32_array::<4>()?;
            let transform_ref = read_name32(r)?;
            let target_ref = read_name32(r)?;
            (
                sphere,
                B3dNodeData::Instance {
                    transform_ref,
                    target_ref,
                },
                None,
            )
        }
        19 => ([0.0; 4], B3dNodeData::Room, Some((1, false))),
        21 => {
            let sphere = r.read_f32_array::<4>()?;
            let slot_count = checked_count("switch_slots", r.read_i32()?, r.remaining(), 0)?;
            if slot_count > 4096 {
                return Err(B3dError::InvalidCount {
                    field: "switch_slots",
                    count: slot_count as i32,
                });
            }
            let initial_index = r.read_i32()?;
            // Slice after 6th raw CP1251 byte (matching C++ `name + 6` without UTF-8 boundary panic).
            let refer_target = if raw_name_end >= 6 && &raw_name[..5] == b"refer" {
                Some(decode_cp1251(&raw_name[6..raw_name_end]))
            } else {
                None
            };
            (
                sphere,
                B3dNodeData::Switch {
                    initial_index,
                    refer_target,
                },
                Some((slot_count, false)),
            )
        }
        24 => {
            let mat = r.read_f32_array::<12>()?;
            let mode_flag = r.read_i32()?;
            (
                [0.0; 4],
                B3dNodeData::Matrix { mat, mode_flag },
                Some((1, false)),
            )
        }
        25 => {
            let pitch_bits = r.read_i32()?;
            let sound_kind = r.read_i32()?;
            let i56 = r.read_i32()?;
            let sound_name = read_name32(r)?;
            let pos = r.read_f32_array::<3>()?;
            let axis = r.read_f32_array::<3>()?;
            let angle_lo = r.read_f32()?;
            let angle_hi = r.read_f32()?;
            let dist_lo = r.read_f32()?;
            let dist_hi = r.read_f32()?;
            let volume = r.read_f32()?;
            (
                [0.0; 4],
                B3dNodeData::SoundSource {
                    pitch_bits,
                    sound_kind,
                    i56,
                    sound_name,
                    pos,
                    axis,
                    angle_lo,
                    angle_hi,
                    dist_lo,
                    dist_hi,
                    volume,
                },
                None,
            )
        }
        26 => {
            let sphere = r.read_f32_array::<4>()?;
            let v1 = r.read_f32_array::<3>()?;
            let v2 = r.read_f32_array::<3>()?;
            let v3 = r.read_f32_array::<3>()?;
            (
                sphere,
                B3dNodeData::MidGroup { v1, v2, v3 },
                Some((1, false)),
            )
        }
        27 => {
            let sphere = r.read_f32_array::<4>()?;
            let word = r.read_i32()?;
            let mode = if (word & 1) != 0 { 0 } else { 1 };
            let align = word >> 1;
            let pos = r.read_f32_array::<3>()?;
            let image_idx = r.read_i32()?;
            (
                sphere,
                B3dNodeData::Billboard {
                    mode,
                    align,
                    pos,
                    image_idx,
                },
                None,
            )
        }
        28 => {
            let sphere = r.read_f32_array::<4>()?;
            let pos = r.read_f32_array::<3>()?;
            let count = checked_count("flat_faces", r.read_i32()?, r.remaining(), 20)?;
            let mut faces = Vec::with_capacity(count);
            for _ in 0..count {
                faces.push(read_flat_face(r)?);
            }
            (sphere, B3dNodeData::FlatFaceChain { pos, faces }, None)
        }
        29 => {
            let sphere = r.read_f32_array::<4>()?;
            let n = checked_count("lod_levels", r.read_i32()?, r.remaining(), 4)?;
            let fl = r.read_i32()?;
            let mode = (fl & 3) as u8;
            let fade = (fl & 8) != 0;
            let center_radius = r.read_f32_array::<4>()?;
            let mut dists = Vec::with_capacity(n);
            for _ in 0..n {
                dists.push(r.read_f32()?);
            }
            (
                sphere,
                B3dNodeData::Lod {
                    mode,
                    fade,
                    center_radius,
                    dists,
                },
                Some((n, false)),
            )
        }
        30 => {
            let sphere = r.read_f32_array::<4>()?;
            let raw_target = read_name32(r)?;
            let (target_room, target_obj, mirror) = match raw_target.find(':') {
                Some(idx) => (
                    Some(raw_target[..idx].to_owned()),
                    raw_target[idx + 1..].to_owned(),
                    false,
                ),
                None => (None, raw_target, name.starts_with("mirror")),
            };
            let corner_a = r.read_f32_array::<3>()?;
            let corner_b = r.read_f32_array::<3>()?;
            (
                sphere,
                B3dNodeData::Portal {
                    target_room,
                    target_obj,
                    mirror,
                    corner_a,
                    corner_b,
                },
                None,
            )
        }
        31 => {
            let sphere = r.read_f32_array::<4>()?;
            let count = checked_count("sprite_lod", r.read_i32()?, r.remaining(), 8)?;
            let pos4 = r.read_f32_array::<4>()?;
            let word = r.read_i32()?;
            let mode = if (word & 1) != 0 { 0 } else { 1 };
            let align = word >> 1;
            let draw_pos = r.read_f32_array::<3>()?;
            let mut levels = Vec::with_capacity(count);
            for _ in 0..count {
                let sz = r.read_f32()?;
                let img = r.read_i32()?;
                levels.push((sz, img));
            }
            (
                sphere,
                B3dNodeData::SpriteLod {
                    pos4,
                    mode,
                    align,
                    draw_pos,
                    levels,
                },
                None,
            )
        }
        33 => {
            const LIGHT_PI: f64 = f64::from_bits(0x4009_21fb_4d12_d84a);
            let sphere = r.read_f32_array::<4>()?;
            let i136 = r.read_i32()?;
            let disabled = r.read_i32()? != 0;
            let light_kind = match r.read_i32()? {
                1 => B3dLightKind::Directional,
                2 => B3dLightKind::Point,
                3 => B3dLightKind::Spot,
                _ => B3dLightKind::Ambient,
            };
            let pos = r.read_f32_array::<3>()?;
            let dir = r.read_f32_array::<3>()?;
            let color = r.read_f32_array::<4>()?;
            let raw_inner = f64::from(r.read_f32()?);
            let cone_inner = if raw_inner > LIGHT_PI {
                f32::from_bits(0x4049_0FDA)
            } else {
                raw_inner as f32
            };
            let raw_outer = f64::from(r.read_f32()?);
            let cone_outer = if raw_outer + f64::from(cone_inner) > LIGHT_PI {
                (LIGHT_PI - f64::from(cone_inner)) as f32
            } else {
                raw_outer as f32
            };
            let extra = r.read_f32_array::<3>()?;
            (
                sphere,
                B3dNodeData::Light {
                    i136,
                    disabled,
                    light_kind,
                    pos,
                    dir,
                    color,
                    cone_inner,
                    cone_outer,
                    extra,
                    legacy_lamp: false,
                },
                Some((1, false)),
            )
        }
        34 => {
            let sphere = r.read_f32_array::<4>()?;
            let _skipped = r.read_i32()?;
            let count = checked_count("point_cloud", r.read_i32()?, r.remaining(), 16)?;
            let mut points = Vec::with_capacity(count);
            for _ in 0..count {
                let p = r.read_f32_array::<3>()?;
                let tag = r.read_i32()?;
                points.push((p, tag));
            }
            (sphere, B3dNodeData::PointCloud { points }, None)
        }
        39 => {
            let sphere = r.read_f32_array::<4>()?;
            let d72 = f64::from(r.read_f32()?);
            let _skipped = r.read_i32()?;
            let d56 = f64::from(r.read_f32()?);
            let d64 = f64::from(r.read_f32()?);
            let i96 = r.read_i32()?;
            (
                sphere,
                B3dNodeData::EnvFog { d56, d64, d72, i96 },
                Some((1, false)),
            )
        }
        40 => {
            let sphere = r.read_f32_array::<4>()?;
            let first = read_name32(r)?;
            let (event_fn, target) = if first.starts_with("$$") {
                (Some(first), None)
            } else {
                (None, Some(first))
            };
            let test_fn = read_name32(r)?;
            let info = read_ints3(r)?;
            (
                sphere,
                B3dNodeData::Callback {
                    event_fn,
                    target,
                    test_fn,
                    info,
                },
                None,
            )
        }
        41 => {
            let params = [
                f64::from(r.read_f32()?),
                f64::from(r.read_f32()?),
                f64::from(r.read_f32()?),
                f64::from(r.read_f32()?),
            ];
            let mat_count = checked_count("env_room_mats", r.read_i32()?, r.remaining(), 4)?;
            let mut mat_table = Vec::with_capacity(mat_count);
            for _ in 0..mat_count {
                mat_table.push(r.read_i32()?);
            }
            (
                [0.0; 4],
                B3dNodeData::EnvRoom { params, mat_table },
                Some((1, false)),
            )
        }
        other => {
            return Err(B3dError::UnknownNodeKind {
                kind: other,
                offset: kind_offset,
            });
        }
    };

    Ok((
        TopOrChild::Node(B3dNode {
            name,
            raw_kind: kind,
            sphere,
            data,
            slots: Vec::new(),
        }),
        child_spec,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::LeWriter;
    use std::path::PathBuf;

    fn write_name32(w: &mut LeWriter, s: &str) {
        let mut buf = [0u8; 32];
        let b = s.as_bytes();
        let n = b.len().min(31);
        buf[..n].copy_from_slice(&b[..n]);
        w.write_bytes(&buf);
    }

    fn build_single_node_b3d(
        mat_names: &[&str],
        write_body: impl FnOnce(&mut LeWriter),
    ) -> Vec<u8> {
        let mut mat_sec = LeWriter::new();
        mat_sec.write_i32(mat_names.len() as i32);
        for m in mat_names {
            write_name32(&mut mat_sec, m);
        }

        let mut node_sec = LeWriter::new();
        node_sec.write_i32(TAG_STREAM_BEGIN);
        node_sec.write_i32(TAG_NODE_BEGIN);
        write_body(&mut node_sec);
        node_sec.write_i32(TAG_NODE_END);
        node_sec.write_i32(TAG_STREAM_END);

        let mat_off_dwords = 6i32; // 24 bytes header
        let node_off_bytes = 24 + mat_sec.as_slice().len();
        assert_eq!(node_off_bytes % 4, 0);
        let node_off_dwords = (node_off_bytes / 4) as i32;
        let total = (node_off_bytes + node_sec.as_slice().len()) as i32;

        let mut out = LeWriter::new();
        out.write_bytes(&B3D_MAGIC);
        out.write_i32(total);
        out.write_i32(mat_off_dwords);
        out.write_i32(mat_sec.as_slice().len() as i32);
        out.write_i32(node_off_dwords);
        out.write_i32(node_sec.as_slice().len() as i32);
        out.write_bytes(mat_sec.as_slice());
        out.write_bytes(node_sec.as_slice());
        out.into_vec()
    }

    #[test]
    fn rejects_bad_magic_and_unknown_kinds_32_38() {
        assert!(matches!(
            parse_b3d(b"BAD!"),
            Err(B3dError::InvalidMagic([b'B', b'A', b'D', b'!']))
        ));
        for bad_kind in [32u32, 38, 42, 999] {
            let bytes = build_single_node_b3d(&[], |w| {
                write_name32(w, "bad");
                w.write_u32(bad_kind);
            });
            assert!(matches!(
                parse_b3d(&bytes),
                Err(B3dError::UnknownNodeKind { kind, .. }) if kind == bad_kind
            ));
        }
    }

    #[test]
    fn cylinder_wire_order_reads_half_length_before_radius() {
        let bytes = build_single_node_b3d(&[], |w| {
            write_name32(w, "cyl");
            w.write_u32(16); // Trigger CylinderInside
            w.write_f32_array(&[0.0, 0.0, 0.0, 10.0]); // sphere
            w.write_f32_array(&[1.0, 2.0, 3.0]); // origin
            w.write_f32_array(&[0.0, 0.0, 1.0]); // axis
            w.write_f32(7.5); // half_length FIRST on disk
            w.write_f32(2.25); // radius SECOND on disk
            w.write_i32_array(&[1, 2, 0]); // ints3
        });
        let f = parse_b3d(&bytes).expect("parse cylinder");
        match &f.nodes[0].data {
            B3dNodeData::Trigger {
                shape:
                    B3dShape::CylinderInside {
                        origin,
                        axis,
                        radius,
                        half_length,
                    },
                ..
            } => {
                assert_eq!(*origin, [1.0, 2.0, 3.0]);
                assert_eq!(*axis, [0.0, 0.0, 1.0]);
                assert_eq!(*radius, 2.25);
                assert_eq!(*half_length, 7.5);
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn flat_face_skips_uvs_when_flag2_clear_even_if_high_byte_nonzero() {
        let bytes = build_single_node_b3d(&[], |w| {
            write_name32(w, "flat");
            w.write_u32(28);
            w.write_f32_array(&[0.0, 0.0, 0.0, 5.0]);
            w.write_f32_array(&[1.0, 2.0, 3.0]);
            w.write_i32(1); // 1 flat face
            w.write_u32(0x0200); // high byte = 2, bit 1 (0x2) CLEAR -> 0 UV pairs!
            w.write_f32(0.0);
            w.write_i32(0);
            w.write_i32(0);
            w.write_i32(2); // 2 vertices (x, z) only
            w.write_f32_array(&[1.0, 2.0, 3.0, 4.0]);
        });
        let f = parse_b3d(&bytes).expect("parse flat face");
        match &f.nodes[0].data {
            B3dNodeData::FlatFaceChain { faces, .. } => {
                assert_eq!(faces.len(), 1);
                assert_eq!(faces[0].xy, vec![[1.0, 2.0], [3.0, 4.0]]);
                assert!(faces[0].uvs.is_empty());
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn synthetic_kind41_env_lamp_mirror_light_disabled_and_refer_switch() {
        // Kind 41 EnvRoom
        let b41 = build_single_node_b3d(&["mat0"], |w| {
            write_name32(w, "env_room");
            w.write_u32(41);
            w.write_f32_array(&[0.1, 0.2, 0.3, 0.4]);
            w.write_i32(2);
            w.write_i32_array(&[0, 1]);
            w.write_i32(0); // 0 children
        });
        let f41 = parse_b3d(&b41).expect("kind 41");
        assert!(matches!(
            &f41.nodes[0].data,
            B3dNodeData::EnvRoom { mat_table, .. } if mat_table == &[0, 1]
        ));

        // Kind 5 env* and lamp*
        let benv = build_single_node_b3d(&[], |w| {
            write_name32(w, "env_fog");
            w.write_u32(5);
            w.write_f32_array(&[0.0; 4]);
            write_name32(w, "150 2000 4 0.5");
            w.write_i32(0);
        });
        let fenv = parse_b3d(&benv).expect("kind 5 env");
        assert!(matches!(
            &fenv.nodes[0].data,
            B3dNodeData::EnvFog { d56, d64, d72, i96 }
                if (*d56 - 150.0).abs() < 1e-9
                    && (*d64 - 2000.0).abs() < 1e-9
                    && (*d72 - 0.5).abs() < 1e-9
                    && *i96 == 4
        ));

        let blamp = build_single_node_b3d(&[], |w| {
            write_name32(w, "lamp_sun");
            w.write_u32(5);
            w.write_f32_array(&[1.0, 2.0, 3.0, 4.0]);
            write_name32(w, "direct");
            w.write_i32(0);
        });
        let flamp = parse_b3d(&blamp).expect("kind 5 lamp");
        assert!(matches!(
            &flamp.nodes[0].data,
            B3dNodeData::Light {
                light_kind: B3dLightKind::Directional,
                disabled: false,
                legacy_lamp: true,
                ..
            }
        ));

        // Kind 30 mirror portal
        let bmir = build_single_node_b3d(&[], |w| {
            write_name32(w, "mirror_left");
            w.write_u32(30);
            w.write_f32_array(&[0.0; 4]);
            write_name32(w, "room_self");
            w.write_f32_array(&[0.0, 0.0, 0.0]);
            w.write_f32_array(&[1.0, 0.0, 2.0]);
        });
        let fmir = parse_b3d(&bmir).expect("mirror portal");
        assert!(matches!(
            &fmir.nodes[0].data,
            B3dNodeData::Portal {
                mirror: true,
                target_room: None,
                target_obj,
                ..
            } if target_obj == "room_self"
        ));

        // Kind 33 disabled light (i140 = 1 => disabled: true)
        let bl33 = build_single_node_b3d(&[], |w| {
            write_name32(w, "headlight");
            w.write_u32(33);
            w.write_f32_array(&[0.0; 4]);
            w.write_i32(0); // i136
            w.write_i32(1); // i140 != 0 => disabled
            w.write_i32(3); // spot
            w.write_f32_array(&[0.0; 3]);
            w.write_f32_array(&[0.0, 1.0, 0.0]);
            w.write_f32_array(&[1.0; 4]);
            w.write_f32(1.0);
            w.write_f32(1.0);
            w.write_f32_array(&[0.0; 3]);
            w.write_i32(0);
        });
        let fl33 = parse_b3d(&bl33).expect("kind 33 light");
        assert!(matches!(
            &fl33.nodes[0].data,
            B3dNodeData::Light {
                disabled: true,
                light_kind: B3dLightKind::Spot,
                ..
            }
        ));

        // Kind 21 refer_* switch
        let bsw = build_single_node_b3d(&[], |w| {
            write_name32(w, "refer_main_sw");
            w.write_u32(21);
            w.write_f32_array(&[0.0; 4]);
            w.write_i32(2); // 2 slots
            w.write_i32(0);
            w.write_i32(0); // 0 children
            w.write_i32(TAG_SLOT_NEXT); // advance slot 0 -> slot 1
        });
        let fsw = parse_b3d(&bsw).expect("kind 21 switch");
        assert!(matches!(
            &fsw.nodes[0].data,
            B3dNodeData::Switch { refer_target: Some(t), .. } if t == "main_sw"
        ));
    }

    #[test]
    fn hostile_inputs_and_edge_cases_handled_safely() {
        // Non-ASCII CP1251 byte at index 5 of `refer*` switch must NOT panic on UTF-8 boundary.
        let b_cyr_refer = build_single_node_b3d(&[], |w| {
            let mut raw = [0u8; 32];
            raw[..7].copy_from_slice(b"refer\xC0a");
            w.write_bytes(&raw);
            w.write_u32(21);
            w.write_f32_array(&[0.0; 4]);
            w.write_i32(1);
            w.write_i32(0);
            w.write_i32(0);
        });
        let f_cyr = parse_b3d(&b_cyr_refer).expect("cyrillic refer switch");
        assert!(matches!(
            &f_cyr.nodes[0].data,
            B3dNodeData::Switch { refer_target: Some(t), .. } if t == "a"
        ));

        // Kind-5 env* with empty text uses retail defaults (d56=300, d64=3000, i96=8, d72=0.3).
        let b_env_def = build_single_node_b3d(&[], |w| {
            write_name32(w, "env_def");
            w.write_u32(5);
            w.write_f32_array(&[0.0; 4]);
            write_name32(w, "");
            w.write_i32(0);
        });
        let f_env_def = parse_b3d(&b_env_def).expect("env defaults");
        assert!(matches!(
            &f_env_def.nodes[0].data,
            B3dNodeData::EnvFog { d56, d64, d72, i96 }
                if *d56 == 300.0 && *d64 == 3000.0 && *d72 == 0.3 && *i96 == 8
        ));

        // Kind 2 BSP slot-1 skip + kind 35 indexed triangles + kind 36 extra UVs.
        let b_bsp = build_single_node_b3d(&[], |w| {
            write_name32(w, "bsp");
            w.write_u32(2);
            w.write_f32_array(&[0.0; 4]); // sphere
            w.write_f32_array(&[0.0, 0.0, 1.0, 0.0]); // split plane
            w.write_i32(1); // 1 child total
            w.write_i32(TAG_SLOT_NEXT); // slot 0 empty -> slot 1 skipped -> slot 2!
            w.write_i32(TAG_NODE_BEGIN);
            write_name32(w, "tri_mesh");
            w.write_u32(35);
            w.write_f32_array(&[0.0; 4]);
            w.write_i32(3); // mesh_kind = 3 (Triangles)
            w.write_i32(0); // mat_idx
            w.write_i32(1); // 1 triangle
            w.write_u32(0);
            w.write_f32(1.0);
            w.write_i32(0);
            w.write_i32(0);
            w.write_i32(3);
            w.write_i32_array(&[0, 1, 2]);
            w.write_i32(TAG_NODE_END);
        });
        let f_bsp = parse_b3d(&b_bsp).expect("bsp + tri mesh");
        assert_eq!(f_bsp.nodes[0].slots.len(), 3);
        assert!(f_bsp.nodes[0].slots[0].is_empty());
        assert!(f_bsp.nodes[0].slots[1].is_empty());
        assert_eq!(f_bsp.nodes[0].slots[2].len(), 1);
        assert!(matches!(
            &f_bsp.nodes[0].slots[2][0].data,
            B3dNodeData::Mesh { mesh_kind: 3, faces: B3dMeshFaces::Triangles(ts), .. } if ts.len() == 1
        ));

        // Kind 36 with extra UVs (`key_kind = (2 << 8) | 3`) and reject `extra_uvs > 255`.
        let b_v36 = build_single_node_b3d(&[], |w| {
            write_name32(w, "vg36");
            w.write_u32(36);
            w.write_f32_array(&[0.0; 4]);
            write_name32(w, "wref");
            write_name32(w, "href");
            w.write_i32((2 << 8) | 3); // 2 extra UV pairs + f32 intensity
            w.write_i32(1); // 1 vertex
            w.write_f32_array(&[1.0, 2.0, 3.0]); // pos
            w.write_f32_array(&[0.1, 0.2]); // uv0
            w.write_f32_array(&[0.3, 0.4, 0.5, 0.6]); // 2 extra uvs
            w.write_f32(0.75); // intensity
            w.write_i32(0); // 0 children
        });
        let f_v36 = parse_b3d(&b_v36).expect("kind 36 extra uvs");
        assert!(matches!(
            &f_v36.nodes[0].data,
            B3dNodeData::VertexGroup2 { extra_uv_count: 2, vertex_kind: 3, vertices, .. }
                if vertices.len() == 1 && vertices[0].extra_uvs.len() == 2
        ));

        let b_v36_oob = build_single_node_b3d(&[], |w| {
            write_name32(w, "vg36_bad");
            w.write_u32(36);
            w.write_f32_array(&[0.0; 4]);
            write_name32(w, "");
            write_name32(w, "");
            w.write_i32(256 << 8); // > 255 extra UVs -> InvalidCount
            w.write_i32(0);
        });
        assert!(matches!(
            parse_b3d(&b_v36_oob),
            Err(B3dError::InvalidCount {
                field: "vertex_extra_uvs",
                ..
            })
        ));

        // Top-level-only kind 1 inside child slot rejected.
        let b_child_k1 = build_single_node_b3d(&[], |w| {
            write_name32(w, "room");
            w.write_u32(19);
            w.write_i32(1); // 1 child
            w.write_i32(TAG_NODE_BEGIN);
            write_name32(w, "bad_group");
            w.write_u32(1);
            w.write_i32(TAG_NODE_END);
        });
        assert!(matches!(
            parse_b3d(&b_child_k1),
            Err(B3dError::TopLevelOnlyNodeInChild { kind: 1, .. })
        ));

        // Negative child count & OOB offset rejected.
        let b_neg = build_single_node_b3d(&[], |w| {
            write_name32(w, "room");
            w.write_u32(19);
            w.write_i32(-5);
        });
        assert!(matches!(
            parse_b3d(&b_neg),
            Err(B3dError::InvalidCount {
                field: "children",
                ..
            })
        ));

        // Deep nesting > MAX_NODE_DEPTH rejected without stack overflow.
        let b_deep = build_single_node_b3d(&[], |w| {
            for _ in 0..=MAX_NODE_DEPTH {
                write_name32(w, "r");
                w.write_u32(19);
                w.write_i32(1);
                w.write_i32(TAG_NODE_BEGIN);
            }
            write_name32(w, "leaf");
            w.write_u32(19);
            w.write_i32(0);
            for _ in 0..=MAX_NODE_DEPTH {
                w.write_i32(TAG_NODE_END);
            }
        });
        assert!(matches!(
            parse_b3d(&b_deep),
            Err(B3dError::MaxDepthExceeded { .. })
        ));
    }

    #[test]
    fn high_poly_32bit_indices_material_ids_and_negative_rejection() {
        // Kind 35 mesh with mat_idx > 65535 and polygon face referencing vertex indices > 65535.
        let b_hi = build_single_node_b3d(&["m0"], |w| {
            write_name32(w, "hi_mesh");
            w.write_u32(35);
            for _ in 0..4 {
                w.write_f32(0.0);
            }
            w.write_i32(0); // mesh_kind = 0 (polygons)
            w.write_i32(70_000); // mat_idx > u16::MAX
            w.write_i32(1); // 1 poly face
            w.write_u32(0); // raw_flags (fl = 1, no UV, no per-vertex attr)
            w.write_f32(1.0);
            w.write_i32(32767);
            w.write_i32(70_000); // aux_idx
            w.write_i32(3); // 3 vertices
            w.write_i32(65_536);
            w.write_i32(65_537);
            w.write_i32(100_000);
        });
        let parsed = parse_b3d(&b_hi).expect("parse high-index b3d");
        match &parsed.nodes[0].data {
            B3dNodeData::Mesh {
                mesh_kind: 0,
                mat_idx: 70_000,
                faces: B3dMeshFaces::Polygons(polys),
            } => {
                assert_eq!(polys.len(), 1);
                let idxs: Vec<u32> = polys[0].vertices.iter().map(|v| v.index).collect();
                assert_eq!(idxs, vec![65_536, 65_537, 100_000]);
            }
            other => panic!("unexpected mesh payload: {other:?}"),
        }

        // Negative face vertex index must fail closed rather than wrap via 16-bit mask.
        let b_neg_idx = build_single_node_b3d(&[], |w| {
            write_name32(w, "bad_mesh");
            w.write_u32(8);
            for _ in 0..4 {
                w.write_f32(0.0);
            }
            w.write_i32(1); // 1 poly face
            w.write_u32(0);
            w.write_f32(1.0);
            w.write_i32(0);
            w.write_i32(0);
            w.write_i32(1);
            w.write_i32(-1);
        });
        assert!(matches!(
            parse_b3d(&b_neg_idx),
            Err(B3dError::InvalidCount {
                field: "face_vertex_index",
                count: -1
            })
        ));
    }

    #[test]
    fn retail_b3d_corpus_all_files_parse_cleanly() {
        let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.is_dir() {
            return;
        }
        let mut files = Vec::new();
        crate::collect_ext(&game_dir, "b3d", &mut files);
        files.sort();
        assert!(
            files.len() >= 45,
            "expected at least 45 retail .b3d files, found {}",
            files.len()
        );
        for path in &files {
            let data = std::fs::read(path).expect("read retail .b3d");
            let parsed = parse_b3d(&data)
                .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
            assert!(
                !parsed.nodes.is_empty() || !parsed.materials.is_empty(),
                "empty parse for {}",
                path.display()
            );
        }
    }
}
