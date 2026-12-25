//! Pure-Rust, zero-dependency, validated `glTF 2.0 / .glb` binary scene parser.
//!
//! Designed as a reusable pure-Rust asset loader (`#![forbid(unsafe_code)]`, zero `serde`,
//! `BTreeMap` deterministic ordering) for 3D `.glb` cabins and future 3D vehicles/upgrades.
//! Converts standard right-handed glTF 2.0 Y-up (`+X` right, `+Y` up, `+Z` toward viewer) into
//! OpenKOR Z-up (`+X` right, `+Y` forward, `+Z` up) via the proper orthogonal rotation
//! `C = R_x(+90°)` (`(x, y, z)_ok = (x, -z, y)_gltf`, `det = +1`, preserving CCW winding).

use std::collections::BTreeMap;
use std::fmt;

use openkor_vfs::{Vfs, VfsError};

use crate::png::{PngError, decode_png_rgba8};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION_2: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const MAX_GLB_BYTES: usize = 64 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 32;
const MAX_VERTICES_TOTAL: usize = 250_000;
const MAX_INDICES_TOTAL: usize = 1_500_000;
const MAX_TEXTURES: usize = 64;
const MAX_TOTAL_TEXTURE_BYTES: usize = 128 * 1024 * 1024;
const MAX_NODES: usize = 2048;

const COMP_BYTE: u32 = 5120;
const COMP_UNSIGNED_BYTE: u32 = 5121;
const COMP_SHORT: u32 = 5122;
const COMP_UNSIGNED_SHORT: u32 = 5123;
const COMP_UNSIGNED_INT: u32 = 5125;
const COMP_FLOAT: u32 = 5126;

const MODE_TRIANGLES: u32 = 4;

/// Typed error returned by [`parse_glb`] and [`parse_glb_vfs`].
#[derive(Debug)]
pub enum GltfError {
    Vfs(VfsError),
    InvalidHeader(&'static str),
    UnsupportedVersion(u32),
    Truncated(&'static str),
    Oversized(&'static str),
    InvalidJson(String),
    InvalidSchema(String),
    OutOfBounds(String),
    UnsupportedFeature(String),
    ImageDecode(PngError),
}

impl fmt::Display for GltfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vfs(e) => write!(f, "glTF VFS error: {e}"),
            Self::InvalidHeader(msg) => write!(f, "glTF invalid header: {msg}"),
            Self::UnsupportedVersion(v) => write!(f, "glTF unsupported version: {v}"),
            Self::Truncated(msg) => write!(f, "glTF truncated: {msg}"),
            Self::Oversized(msg) => write!(f, "glTF oversized: {msg}"),
            Self::InvalidJson(msg) => write!(f, "glTF invalid JSON: {msg}"),
            Self::InvalidSchema(msg) => write!(f, "glTF invalid schema: {msg}"),
            Self::OutOfBounds(msg) => write!(f, "glTF out of bounds: {msg}"),
            Self::UnsupportedFeature(msg) => write!(f, "glTF unsupported feature: {msg}"),
            Self::ImageDecode(e) => write!(f, "glTF embedded PNG decode error: {e}"),
        }
    }
}

impl std::error::Error for GltfError {}

impl From<VfsError> for GltfError {
    fn from(value: VfsError) -> Self {
        Self::Vfs(value)
    }
}

impl From<PngError> for GltfError {
    fn from(value: PngError) -> Self {
        Self::ImageDecode(value)
    }
}

/// glTF 2.0 alpha rendering mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GltfAlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// Parsed glTF 2.0 PBR metallic-roughness material.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfMaterial {
    pub name: String,
    pub base_color_factor: [f32; 4],
    pub base_color_texture: Option<usize>,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub metallic_roughness_texture: Option<usize>,
    pub normal_texture: Option<usize>,
    pub normal_scale: f32,
    pub emissive_factor: [f32; 3],
    pub emissive_texture: Option<usize>,
    pub alpha_mode: GltfAlphaMode,
    pub double_sided: bool,
}

impl Default for GltfMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            base_color_texture: None,
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_texture: None,
            alpha_mode: GltfAlphaMode::Opaque,
            double_sided: false,
        }
    }
}

/// Decoded RGBA8 embedded glTF PNG texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GltfTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Vertex already converted into OpenKOR right-handed Z-up coordinates (`+X` right, `+Y` forward, `+Z` up).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GltfVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub color: [u8; 4],
}

/// Triangle-list mesh primitive in OpenKOR Z-up space.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfPrimitive {
    pub vertices: Vec<GltfVertex>,
    pub indices: Vec<u32>,
    pub material: Option<usize>,
    pub has_uv1: bool,
}

/// Named mesh composed of one or more primitives.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfMesh {
    pub name: String,
    pub primitives: Vec<GltfPrimitive>,
}

/// Scene graph node with local column-major 4×4 transform already converted to OpenKOR Z-up.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfNode {
    pub name: String,
    pub mesh: Option<usize>,
    pub children: Vec<usize>,
    /// Column-major 4×4 local transform in OpenKOR Z-up coordinates.
    pub local_matrix: [f32; 16],
    /// True when the upper-3×3 determinant of `local_matrix` is negative (mirrored scale).
    pub local_det_negative: bool,
}

/// Complete decoded glTF 2.0 scene in OpenKOR Z-up coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GltfScene {
    pub nodes: Vec<GltfNode>,
    pub roots: Vec<usize>,
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfMaterial>,
    pub textures: Vec<GltfTexture>,
}

/// Parses a binary `.glb` file directly from [`Vfs`].
pub fn parse_glb_vfs(vfs: &dyn Vfs, path: &str) -> Result<GltfScene, GltfError> {
    let bytes = vfs.read(path)?;
    parse_glb(&bytes)
}

/// Parses a binary glTF 2.0 (`.glb`) buffer into a validated OpenKOR Z-up [`GltfScene`].
pub fn parse_glb(bytes: &[u8]) -> Result<GltfScene, GltfError> {
    if bytes.len() > MAX_GLB_BYTES {
        return Err(GltfError::Oversized("GLB exceeds 64 MiB limit"));
    }
    if bytes.len() < 12 {
        return Err(GltfError::Truncated("GLB header shorter than 12 bytes"));
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic != GLB_MAGIC {
        return Err(GltfError::InvalidHeader("missing 'glTF' magic"));
    }
    let version = read_u32_le(bytes, 4)?;
    if version != GLB_VERSION_2 {
        return Err(GltfError::UnsupportedVersion(version));
    }
    let total_len = read_u32_le(bytes, 8)? as usize;
    if total_len < 12 || total_len > bytes.len() {
        return Err(GltfError::Truncated("GLB length exceeds buffer size"));
    }

    let mut pos = 12usize;
    let mut json_bytes: Option<&[u8]> = None;
    let mut bin_bytes: Option<&[u8]> = None;
    while pos + 8 <= total_len {
        let chunk_len = read_u32_le(bytes, pos)? as usize;
        let chunk_type = read_u32_le(bytes, pos + 4)?;
        pos += 8;
        let end = pos
            .checked_add(chunk_len)
            .ok_or(GltfError::Truncated("chunk length overflow"))?;
        if end > total_len {
            return Err(GltfError::Truncated("chunk extends past GLB end"));
        }
        let payload = &bytes[pos..end];
        if chunk_type == CHUNK_JSON && json_bytes.is_none() {
            json_bytes = Some(payload);
        } else if chunk_type == CHUNK_BIN && bin_bytes.is_none() {
            bin_bytes = Some(payload);
        }
        pos = end;
    }

    let json_raw = json_bytes.ok_or(GltfError::InvalidHeader("missing JSON chunk"))?;
    let json_str = std::str::from_utf8(json_raw)
        .map_err(|_| GltfError::InvalidJson("JSON chunk is not valid UTF-8".to_owned()))?;
    let root = parse_json(json_str)?;
    let root_obj = root
        .as_object()
        .ok_or_else(|| GltfError::InvalidSchema("root JSON must be an object".to_owned()))?;

    // Reject unsupported required extensions cleanly.
    if let Some(req) = root_obj
        .get("extensionsRequired")
        .and_then(JsonValue::as_array)
    {
        for ext in req {
            if let Some(name) = ext.as_str() {
                return Err(GltfError::UnsupportedFeature(format!(
                    "required extension '{name}' is not supported"
                )));
            }
        }
    }

    let bin = bin_bytes.unwrap_or(&[]);
    let buffer_views = parse_buffer_views(root_obj, bin.len())?;
    let accessors = parse_accessors(root_obj, &buffer_views)?;
    let textures = parse_textures(root_obj, &buffer_views, bin)?;
    let materials = parse_materials(root_obj, textures.len())?;
    let meshes = parse_meshes(root_obj, &accessors, &buffer_views, bin, materials.len())?;
    let (nodes, roots) = parse_nodes_and_roots(root_obj, meshes.len())?;

    Ok(GltfScene {
        nodes,
        roots,
        meshes,
        materials,
        textures,
    })
}

// ============================================================================
// Coordinate Conversion (`C = R_x(+90°)`: glTF Y-up -> OpenKOR Z-up, det = +1)
// ============================================================================

/// Converts a 3D position or normal from glTF Y-up (`+X` right, `+Y` up, `+Z` back) to
/// OpenKOR Z-up (`+X` right, `+Y` forward, `+Z` up): `(x, -z, y)`.
#[inline]
#[must_use]
pub const fn vec3_gltf_to_ok(v: [f32; 3]) -> [f32; 3] {
    [v[0], -v[2], v[1]]
}

/// Converts a unit quaternion `[x, y, z, w]` from glTF Y-up to OpenKOR Z-up via `C = R_x(+90°)`.
#[inline]
#[must_use]
pub fn quat_gltf_to_ok(q: [f32; 4]) -> [f32; 4] {
    let raw = [q[0], -q[2], q[1], q[3]];
    let len_sq = raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3];
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = len_sq.sqrt().recip();
        [raw[0] * inv, raw[1] * inv, raw[2] * inv, raw[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Converts a scale vector from glTF Y-up to OpenKOR Z-up: `(sx, sz, sy)`.
#[inline]
#[must_use]
pub const fn scale_gltf_to_ok(s: [f32; 3]) -> [f32; 3] {
    [s[0], s[2], s[1]]
}

/// Converts a column-major 4×4 matrix from glTF Y-up to OpenKOR Z-up via `C * M * C^T`.
#[must_use]
pub fn mat4_gltf_to_ok(m: [f32; 16]) -> [f32; 16] {
    // Basis change `C = R_x(+90°)` (column-major):
    // col0 = (1, 0, 0, 0), col1 = (0, 0, 1, 0), col2 = (0, -1, 0, 0), col3 = (0, 0, 0, 1)
    let c: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, -1.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let ct: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    mat4_mul_col(&mat4_mul_col(&c, &m), &ct)
}

/// Multiplies two column-major 4×4 matrices (`a * b`).
#[must_use]
pub fn mat4_mul_col(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

/// Builds a column-major 4×4 TRS matrix `T * R * S` in OpenKOR Z-up space.
#[must_use]
pub fn mat4_from_trs(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> [f32; 16] {
    let [x, y, z, w] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    let r00 = 1.0 - 2.0 * (yy + zz);
    let r10 = 2.0 * (xy + wz);
    let r20 = 2.0 * (xz - wy);

    let r01 = 2.0 * (xy - wz);
    let r11 = 1.0 - 2.0 * (xx + zz);
    let r21 = 2.0 * (yz + wx);

    let r02 = 2.0 * (xz + wy);
    let r12 = 2.0 * (yz - wx);
    let r22 = 1.0 - 2.0 * (xx + yy);

    [
        r00 * s[0],
        r10 * s[0],
        r20 * s[0],
        0.0,
        r01 * s[1],
        r11 * s[1],
        r21 * s[1],
        0.0,
        r02 * s[2],
        r12 * s[2],
        r22 * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

/// Computes the determinant of the upper-left 3×3 block of a column-major 4×4 matrix.
#[inline]
#[must_use]
pub fn mat4_det3(m: &[f32; 16]) -> f32 {
    let a00 = m[0];
    let a10 = m[1];
    let a20 = m[2];
    let a01 = m[4];
    let a11 = m[5];
    let a21 = m[6];
    let a02 = m[8];
    let a12 = m[9];
    let a22 = m[10];
    a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)
}

// ============================================================================
// Binary & Accessor Readers
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct BufferView {
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct Accessor {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u32,
    normalized: bool,
    count: usize,
    elem_count: usize,
}

fn parse_buffer_views(
    root: &BTreeMap<String, JsonValue>,
    bin_len: usize,
) -> Result<Vec<BufferView>, GltfError> {
    let Some(arr) = root.get("bufferViews").and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let obj = v.as_object().ok_or_else(|| {
            GltfError::InvalidSchema(format!("bufferViews[{idx}] must be an object"))
        })?;
        let buf_idx = json_usize(obj.get("buffer")).unwrap_or(0);
        if buf_idx != 0 {
            return Err(GltfError::UnsupportedFeature(format!(
                "bufferViews[{idx}] references external buffer {buf_idx}"
            )));
        }
        let byte_offset = json_usize(obj.get("byteOffset")).unwrap_or(0);
        let byte_length = json_usize(obj.get("byteLength")).ok_or_else(|| {
            GltfError::InvalidSchema(format!("bufferViews[{idx}] missing byteLength"))
        })?;
        let byte_stride = obj.get("byteStride").and_then(|s| json_usize(Some(s)));
        if let Some(st) = byte_stride
            && !(4..=252).contains(&st)
        {
            return Err(GltfError::InvalidSchema(format!(
                "bufferViews[{idx}] invalid byteStride {st}"
            )));
        }
        let end = byte_offset
            .checked_add(byte_length)
            .ok_or_else(|| GltfError::OutOfBounds(format!("bufferViews[{idx}] offset overflow")))?;
        if end > bin_len {
            return Err(GltfError::OutOfBounds(format!(
                "bufferViews[{idx}] [{byte_offset}..{end}] exceeds BIN chunk ({bin_len})"
            )));
        }
        out.push(BufferView {
            byte_offset,
            byte_length,
            byte_stride,
        });
    }
    Ok(out)
}

fn parse_accessors(
    root: &BTreeMap<String, JsonValue>,
    views: &[BufferView],
) -> Result<Vec<Accessor>, GltfError> {
    let Some(arr) = root.get("accessors").and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, v) in arr.iter().enumerate() {
        let obj = v.as_object().ok_or_else(|| {
            GltfError::InvalidSchema(format!("accessors[{idx}] must be an object"))
        })?;
        if obj.contains_key("sparse") {
            return Err(GltfError::UnsupportedFeature(format!(
                "accessors[{idx}] uses sparse accessors"
            )));
        }
        let buffer_view = obj.get("bufferView").and_then(|x| json_usize(Some(x)));
        let byte_offset = json_usize(obj.get("byteOffset")).unwrap_or(0);
        let component_type = json_u32(obj.get("componentType")).ok_or_else(|| {
            GltfError::InvalidSchema(format!("accessors[{idx}] missing componentType"))
        })?;
        let normalized = obj
            .get("normalized")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let count = json_usize(obj.get("count"))
            .ok_or_else(|| GltfError::InvalidSchema(format!("accessors[{idx}] missing count")))?;
        let ty_str = obj
            .get("type")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| GltfError::InvalidSchema(format!("accessors[{idx}] missing type")))?;
        let elem_count = match ty_str {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT2" => 4,
            "MAT3" => 9,
            "MAT4" => 16,
            other => {
                return Err(GltfError::InvalidSchema(format!(
                    "accessors[{idx}] unknown type '{other}'"
                )));
            }
        };
        let comp_size = component_byte_size(component_type).ok_or_else(|| {
            GltfError::InvalidSchema(format!(
                "accessors[{idx}] unknown componentType {component_type}"
            ))
        })?;
        if let Some(bv_idx) = buffer_view {
            let bv = views.get(bv_idx).ok_or_else(|| {
                GltfError::OutOfBounds(format!("accessors[{idx}] bad bufferView {bv_idx}"))
            })?;
            let elem_bytes = comp_size.saturating_mul(elem_count);
            let stride = bv.byte_stride.unwrap_or(elem_bytes);
            if stride < elem_bytes {
                return Err(GltfError::InvalidSchema(format!(
                    "accessors[{idx}] stride {stride} < element size {elem_bytes}"
                )));
            }
            if count > 0 {
                let needed = byte_offset
                    .checked_add((count - 1).saturating_mul(stride))
                    .and_then(|o| o.checked_add(elem_bytes))
                    .ok_or_else(|| GltfError::OutOfBounds(format!("accessors[{idx}] overflow")))?;
                if needed > bv.byte_length {
                    return Err(GltfError::OutOfBounds(format!(
                        "accessors[{idx}] needs {needed} bytes > bufferView length {}",
                        bv.byte_length
                    )));
                }
            }
        }
        out.push(Accessor {
            buffer_view,
            byte_offset,
            component_type,
            normalized,
            count,
            elem_count,
        });
    }
    Ok(out)
}

fn component_byte_size(comp: u32) -> Option<usize> {
    match comp {
        COMP_BYTE | COMP_UNSIGNED_BYTE => Some(1),
        COMP_SHORT | COMP_UNSIGNED_SHORT => Some(2),
        COMP_UNSIGNED_INT | COMP_FLOAT => Some(4),
        _ => None,
    }
}

fn read_accessor_f32_elem(
    acc: &Accessor,
    views: &[BufferView],
    bin: &[u8],
    index: usize,
    comp_idx: usize,
) -> Result<f32, GltfError> {
    if index >= acc.count || comp_idx >= acc.elem_count {
        return Err(GltfError::OutOfBounds(
            "accessor element index out of bounds".to_owned(),
        ));
    }
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(0.0);
    };
    let bv = &views[bv_idx];
    let comp_size = component_byte_size(acc.component_type).unwrap_or(4);
    let stride = bv.byte_stride.unwrap_or(comp_size * acc.elem_count);
    let off = bv.byte_offset + acc.byte_offset + index * stride + comp_idx * comp_size;
    match acc.component_type {
        COMP_FLOAT => Ok(f32::from_bits(read_u32_le(bin, off)?)),
        COMP_UNSIGNED_BYTE => {
            let v = *bin
                .get(off)
                .ok_or_else(|| GltfError::OutOfBounds("u8 out of bounds".to_owned()))?;
            Ok(if acc.normalized {
                f32::from(v) / 255.0
            } else {
                f32::from(v)
            })
        }
        COMP_BYTE => {
            let v = *bin
                .get(off)
                .ok_or_else(|| GltfError::OutOfBounds("i8 out of bounds".to_owned()))?
                as i8;
            Ok(if acc.normalized {
                (f32::from(v) / 127.0).max(-1.0)
            } else {
                f32::from(v)
            })
        }
        COMP_UNSIGNED_SHORT => {
            let v = read_u16_le(bin, off)?;
            Ok(if acc.normalized {
                f32::from(v) / 65535.0
            } else {
                f32::from(v)
            })
        }
        COMP_SHORT => {
            let v = read_u16_le(bin, off)? as i16;
            Ok(if acc.normalized {
                (f32::from(v) / 32767.0).max(-1.0)
            } else {
                f32::from(v)
            })
        }
        COMP_UNSIGNED_INT => {
            let v = read_u32_le(bin, off)?;
            Ok(v as f32)
        }
        other => Err(GltfError::InvalidSchema(format!(
            "unsupported accessor componentType {other}"
        ))),
    }
}

fn read_accessor_u32_scalar(
    acc: &Accessor,
    views: &[BufferView],
    bin: &[u8],
    index: usize,
) -> Result<u32, GltfError> {
    if acc.elem_count != 1 || index >= acc.count {
        return Err(GltfError::OutOfBounds(
            "index accessor out of bounds".to_owned(),
        ));
    }
    let Some(bv_idx) = acc.buffer_view else {
        return Ok(0);
    };
    let bv = &views[bv_idx];
    let comp_size = component_byte_size(acc.component_type).unwrap_or(4);
    let stride = bv.byte_stride.unwrap_or(comp_size);
    let off = bv.byte_offset + acc.byte_offset + index * stride;
    match acc.component_type {
        COMP_UNSIGNED_BYTE => {
            Ok(u32::from(*bin.get(off).ok_or_else(|| {
                GltfError::OutOfBounds("index u8 out of bounds".to_owned())
            })?))
        }
        COMP_UNSIGNED_SHORT => Ok(u32::from(read_u16_le(bin, off)?)),
        COMP_UNSIGNED_INT => read_u32_le(bin, off),
        other => Err(GltfError::InvalidSchema(format!(
            "invalid index componentType {other}"
        ))),
    }
}

// ============================================================================
// Textures, Materials, Meshes, and Nodes
// ============================================================================

fn parse_textures(
    root: &BTreeMap<String, JsonValue>,
    views: &[BufferView],
    bin: &[u8],
) -> Result<Vec<GltfTexture>, GltfError> {
    let images_arr = root.get("images").and_then(JsonValue::as_array);
    let textures_arr = root.get("textures").and_then(JsonValue::as_array);
    let Some(tex_arr) = textures_arr else {
        return Ok(Vec::new());
    };
    if tex_arr.len() > MAX_TEXTURES {
        return Err(GltfError::Oversized("too many textures in GLB"));
    }
    let img_arr = images_arr.map(Vec::as_slice).unwrap_or(&[]);
    let mut decoded_images: BTreeMap<usize, GltfTexture> = BTreeMap::new();
    let mut total_tex_bytes = 0usize;
    let mut out = Vec::with_capacity(tex_arr.len());

    for (t_idx, tv) in tex_arr.iter().enumerate() {
        let tobj = tv.as_object().ok_or_else(|| {
            GltfError::InvalidSchema(format!("textures[{t_idx}] must be an object"))
        })?;
        let src_idx = json_usize(tobj.get("source")).ok_or_else(|| {
            GltfError::InvalidSchema(format!("textures[{t_idx}] missing source image index"))
        })?;
        if let Some(existing) = decoded_images.get(&src_idx) {
            total_tex_bytes = total_tex_bytes.saturating_add(existing.rgba.len());
            if total_tex_bytes > MAX_TOTAL_TEXTURE_BYTES {
                return Err(GltfError::Oversized(
                    "total decoded GLB texture bytes exceed cap",
                ));
            }
            out.push(existing.clone());
            continue;
        }
        let iv = img_arr.get(src_idx).ok_or_else(|| {
            GltfError::OutOfBounds(format!("textures[{t_idx}] bad image index {src_idx}"))
        })?;
        let iobj = iv.as_object().ok_or_else(|| {
            GltfError::InvalidSchema(format!("images[{src_idx}] must be an object"))
        })?;
        if iobj.contains_key("uri") {
            return Err(GltfError::UnsupportedFeature(format!(
                "images[{src_idx}] external/data URI is unsupported; embed PNG in GLB bufferView"
            )));
        }
        if let Some(mime) = iobj.get("mimeType").and_then(JsonValue::as_str)
            && !mime.eq_ignore_ascii_case("image/png")
        {
            return Err(GltfError::UnsupportedFeature(format!(
                "images[{src_idx}] unsupported mimeType '{mime}' (only image/png supported)"
            )));
        }
        let bv_idx = json_usize(iobj.get("bufferView")).ok_or_else(|| {
            GltfError::InvalidSchema(format!("images[{src_idx}] missing bufferView"))
        })?;
        let bv = views.get(bv_idx).ok_or_else(|| {
            GltfError::OutOfBounds(format!("images[{src_idx}] bad bufferView {bv_idx}"))
        })?;
        let png_bytes = &bin[bv.byte_offset..bv.byte_offset + bv.byte_length];
        let png = decode_png_rgba8(png_bytes)?;
        total_tex_bytes = total_tex_bytes.saturating_add(png.rgba.len());
        if total_tex_bytes > MAX_TOTAL_TEXTURE_BYTES {
            return Err(GltfError::Oversized(
                "total decoded GLB texture bytes exceed cap",
            ));
        }
        let tex = GltfTexture {
            width: png.width,
            height: png.height,
            rgba: png.rgba,
        };
        decoded_images.insert(src_idx, tex.clone());
        out.push(tex);
    }
    Ok(out)
}

fn parse_tex_info(val: Option<&JsonValue>, tex_count: usize) -> Result<Option<usize>, GltfError> {
    let Some(obj) = val.and_then(JsonValue::as_object) else {
        return Ok(None);
    };
    let idx = json_usize(obj.get("index"))
        .ok_or_else(|| GltfError::InvalidSchema("textureInfo missing index".to_owned()))?;
    if idx >= tex_count {
        return Err(GltfError::OutOfBounds(format!(
            "texture index {idx} >= textures.len() ({tex_count})"
        )));
    }
    Ok(Some(idx))
}

fn parse_materials(
    root: &BTreeMap<String, JsonValue>,
    tex_count: usize,
) -> Result<Vec<GltfMaterial>, GltfError> {
    let Some(arr) = root.get("materials").and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, mv) in arr.iter().enumerate() {
        let obj = mv.as_object().ok_or_else(|| {
            GltfError::InvalidSchema(format!("materials[{idx}] must be an object"))
        })?;
        let mut mat = GltfMaterial {
            name: obj
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned(),
            double_sided: obj
                .get("doubleSided")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            ..GltfMaterial::default()
        };
        if let Some(pbr) = obj
            .get("pbrMetallicRoughness")
            .and_then(JsonValue::as_object)
        {
            if let Some(bcf) = json_f32_array::<4>(pbr.get("baseColorFactor")) {
                mat.base_color_factor = bcf;
            }
            mat.base_color_texture = parse_tex_info(pbr.get("baseColorTexture"), tex_count)?;
            if let Some(mf) = pbr.get("metallicFactor").and_then(JsonValue::as_f32) {
                mat.metallic_factor = mf.clamp(0.0, 1.0);
            }
            if let Some(rf) = pbr.get("roughnessFactor").and_then(JsonValue::as_f32) {
                mat.roughness_factor = rf.clamp(0.0, 1.0);
            }
            mat.metallic_roughness_texture =
                parse_tex_info(pbr.get("metallicRoughnessTexture"), tex_count)?;
        }
        if let Some(nt) = obj.get("normalTexture") {
            mat.normal_texture = parse_tex_info(Some(nt), tex_count)?;
            if let Some(sc) = nt
                .as_object()
                .and_then(|o| o.get("scale"))
                .and_then(JsonValue::as_f32)
            {
                mat.normal_scale = sc;
            }
        }
        mat.emissive_texture = parse_tex_info(obj.get("emissiveTexture"), tex_count)?;
        if let Some(ef) = json_f32_array::<3>(obj.get("emissiveFactor")) {
            mat.emissive_factor = ef;
        }
        let cutoff = obj
            .get("alphaCutoff")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.5)
            .clamp(0.0, 1.0);
        mat.alpha_mode = match obj.get("alphaMode").and_then(JsonValue::as_str) {
            Some("MASK") => GltfAlphaMode::Mask { cutoff },
            Some("BLEND") => GltfAlphaMode::Blend,
            _ => GltfAlphaMode::Opaque,
        };
        out.push(mat);
    }
    Ok(out)
}

fn parse_meshes(
    root: &BTreeMap<String, JsonValue>,
    accessors: &[Accessor],
    views: &[BufferView],
    bin: &[u8],
    mat_count: usize,
) -> Result<Vec<GltfMesh>, GltfError> {
    let Some(arr) = root.get("meshes").and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    let mut total_verts = 0usize;
    let mut total_indices = 0usize;

    for (m_idx, mv) in arr.iter().enumerate() {
        let mobj = mv.as_object().ok_or_else(|| {
            GltfError::InvalidSchema(format!("meshes[{m_idx}] must be an object"))
        })?;
        let name = mobj
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let prims_arr = mobj
            .get("primitives")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                GltfError::InvalidSchema(format!("meshes[{m_idx}] missing primitives"))
            })?;
        let mut primitives = Vec::with_capacity(prims_arr.len());

        for (p_idx, pv) in prims_arr.iter().enumerate() {
            let pobj = pv.as_object().ok_or_else(|| {
                GltfError::InvalidSchema(format!("meshes[{m_idx}].primitives[{p_idx}] not object"))
            })?;
            let mode = json_u32(pobj.get("mode")).unwrap_or(MODE_TRIANGLES);
            if mode != MODE_TRIANGLES {
                return Err(GltfError::UnsupportedFeature(format!(
                    "meshes[{m_idx}].primitives[{p_idx}] mode {mode} (only TRIANGLES=4 supported)"
                )));
            }
            if let Some(exts) = pobj.get("extensions").and_then(JsonValue::as_object)
                && exts.contains_key("KHR_draco_mesh_compression")
            {
                return Err(GltfError::UnsupportedFeature(
                    "KHR_draco_mesh_compression is not supported".to_owned(),
                ));
            }
            let material = match pobj.get("material").and_then(|v| json_usize(Some(v))) {
                Some(mi) if mi < mat_count => Some(mi),
                Some(mi) => {
                    return Err(GltfError::OutOfBounds(format!(
                        "primitive material {mi} >= materials.len() ({mat_count})"
                    )));
                }
                None => None,
            };
            let attrs = pobj
                .get("attributes")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    GltfError::InvalidSchema(format!(
                        "meshes[{m_idx}].primitives[{p_idx}] missing attributes"
                    ))
                })?;

            let pos_idx = json_usize(attrs.get("POSITION")).ok_or_else(|| {
                GltfError::InvalidSchema(format!(
                    "meshes[{m_idx}].primitives[{p_idx}] missing POSITION"
                ))
            })?;
            let pos_acc = accessors
                .get(pos_idx)
                .ok_or_else(|| GltfError::OutOfBounds("POSITION accessor out of bounds".into()))?;
            if pos_acc.elem_count != 3 {
                return Err(GltfError::InvalidSchema(
                    "POSITION accessor must be VEC3".into(),
                ));
            }
            let vcount = pos_acc.count;
            if vcount > MAX_VERTICES_TOTAL
                || total_verts.saturating_add(vcount) > MAX_VERTICES_TOTAL
            {
                return Err(GltfError::Oversized("total GLB vertex count exceeds cap"));
            }
            let norm_acc = attrs
                .get("NORMAL")
                .and_then(|v| json_usize(Some(v)))
                .map(|i| {
                    accessors
                        .get(i)
                        .ok_or_else(|| GltfError::OutOfBounds("NORMAL accessor OOB".into()))
                })
                .transpose()?;
            let uv0_acc = attrs
                .get("TEXCOORD_0")
                .and_then(|v| json_usize(Some(v)))
                .map(|i| {
                    accessors
                        .get(i)
                        .ok_or_else(|| GltfError::OutOfBounds("TEXCOORD_0 accessor OOB".into()))
                })
                .transpose()?;
            let uv1_acc = attrs
                .get("TEXCOORD_1")
                .and_then(|v| json_usize(Some(v)))
                .map(|i| {
                    accessors
                        .get(i)
                        .ok_or_else(|| GltfError::OutOfBounds("TEXCOORD_1 accessor OOB".into()))
                })
                .transpose()?;
            let col_acc = attrs
                .get("COLOR_0")
                .and_then(|v| json_usize(Some(v)))
                .map(|i| {
                    accessors
                        .get(i)
                        .ok_or_else(|| GltfError::OutOfBounds("COLOR_0 accessor OOB".into()))
                })
                .transpose()?;

            let raw_indices: Vec<u32> = if let Some(ind_val) = pobj.get("indices") {
                let ind_idx = json_usize(Some(ind_val))
                    .ok_or_else(|| GltfError::InvalidSchema("indices must be uint".into()))?;
                let ind_acc = accessors
                    .get(ind_idx)
                    .ok_or_else(|| GltfError::OutOfBounds("indices accessor OOB".into()))?;
                total_indices = total_indices.saturating_add(ind_acc.count);
                if total_indices > MAX_INDICES_TOTAL {
                    return Err(GltfError::Oversized("total GLB index count exceeds cap"));
                }
                let mut inds = Vec::with_capacity(ind_acc.count);
                for i in 0..ind_acc.count {
                    let idx_val = read_accessor_u32_scalar(ind_acc, views, bin, i)?;
                    if (idx_val as usize) >= vcount {
                        return Err(GltfError::OutOfBounds(format!(
                            "vertex index {idx_val} >= vertex count {vcount}"
                        )));
                    }
                    inds.push(idx_val);
                }
                inds
            } else {
                total_indices = total_indices.saturating_add(vcount);
                if total_indices > MAX_INDICES_TOTAL {
                    return Err(GltfError::Oversized("total GLB index count exceeds cap"));
                }
                (0..vcount as u32).collect()
            };

            let mut vertices = Vec::with_capacity(vcount);
            for i in 0..vcount {
                let px = read_accessor_f32_elem(pos_acc, views, bin, i, 0)?;
                let py = read_accessor_f32_elem(pos_acc, views, bin, i, 1)?;
                let pz = read_accessor_f32_elem(pos_acc, views, bin, i, 2)?;
                let pos = vec3_gltf_to_ok([px, py, pz]);
                let normal = if let Some(na) = norm_acc {
                    if na.elem_count != 3 || i >= na.count {
                        return Err(GltfError::InvalidSchema("NORMAL accessor mismatch".into()));
                    }
                    let nx = read_accessor_f32_elem(na, views, bin, i, 0)?;
                    let ny = read_accessor_f32_elem(na, views, bin, i, 1)?;
                    let nz = read_accessor_f32_elem(na, views, bin, i, 2)?;
                    normalize3(vec3_gltf_to_ok([nx, ny, nz]), [0.0, 0.0, 1.0])
                } else {
                    [0.0, 0.0, 1.0]
                };
                let uv0 = if let Some(ua) = uv0_acc {
                    if ua.elem_count != 2 || i >= ua.count {
                        return Err(GltfError::InvalidSchema("TEXCOORD_0 mismatch".into()));
                    }
                    [
                        read_accessor_f32_elem(ua, views, bin, i, 0)?,
                        read_accessor_f32_elem(ua, views, bin, i, 1)?,
                    ]
                } else {
                    [0.0, 0.0]
                };
                let uv1 = if let Some(ua) = uv1_acc {
                    if ua.elem_count != 2 || i >= ua.count {
                        return Err(GltfError::InvalidSchema("TEXCOORD_1 mismatch".into()));
                    }
                    [
                        read_accessor_f32_elem(ua, views, bin, i, 0)?,
                        read_accessor_f32_elem(ua, views, bin, i, 1)?,
                    ]
                } else {
                    uv0
                };
                let color = if let Some(ca) = col_acc {
                    if !(ca.elem_count == 3 || ca.elem_count == 4) || i >= ca.count {
                        return Err(GltfError::InvalidSchema("COLOR_0 mismatch".into()));
                    }
                    let r = read_accessor_f32_elem(ca, views, bin, i, 0)?;
                    let g = read_accessor_f32_elem(ca, views, bin, i, 1)?;
                    let b = read_accessor_f32_elem(ca, views, bin, i, 2)?;
                    let a = if ca.elem_count == 4 {
                        read_accessor_f32_elem(ca, views, bin, i, 3)?
                    } else {
                        1.0
                    };
                    [
                        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (a.clamp(0.0, 1.0) * 255.0).round() as u8,
                    ]
                } else {
                    [255, 255, 255, 255]
                };
                vertices.push(GltfVertex {
                    pos,
                    normal,
                    uv0,
                    uv1,
                    color,
                });
            }

            // glTF 2.0 §3.7.2.1: synthesize flat face normals when NORMAL is omitted.
            let (final_verts, final_inds) = if norm_acc.is_none() {
                let tri_count = raw_indices.len() / 3;
                let expanded_v = tri_count * 3;
                total_verts = total_verts.saturating_add(expanded_v);
                if total_verts > MAX_VERTICES_TOTAL {
                    return Err(GltfError::Oversized("total GLB vertex count exceeds cap"));
                }
                let mut flat_verts = Vec::with_capacity(expanded_v);
                let mut flat_inds = Vec::with_capacity(expanded_v);
                for t in 0..tri_count {
                    let mut v0 = vertices[raw_indices[t * 3] as usize];
                    let mut v1 = vertices[raw_indices[t * 3 + 1] as usize];
                    let mut v2 = vertices[raw_indices[t * 3 + 2] as usize];
                    let e1 = [
                        v1.pos[0] - v0.pos[0],
                        v1.pos[1] - v0.pos[1],
                        v1.pos[2] - v0.pos[2],
                    ];
                    let e2 = [
                        v2.pos[0] - v0.pos[0],
                        v2.pos[1] - v0.pos[1],
                        v2.pos[2] - v0.pos[2],
                    ];
                    let fnrm = normalize3(cross3(e1, e2), [0.0, 0.0, 1.0]);
                    v0.normal = fnrm;
                    v1.normal = fnrm;
                    v2.normal = fnrm;
                    let base = flat_verts.len() as u32;
                    flat_verts.push(v0);
                    flat_verts.push(v1);
                    flat_verts.push(v2);
                    flat_inds.extend_from_slice(&[base, base + 1, base + 2]);
                }
                (flat_verts, flat_inds)
            } else {
                total_verts = total_verts.saturating_add(vertices.len());
                if total_verts > MAX_VERTICES_TOTAL {
                    return Err(GltfError::Oversized("total GLB vertex count exceeds cap"));
                }
                (vertices, raw_indices)
            };

            primitives.push(GltfPrimitive {
                vertices: final_verts,
                indices: final_inds,
                material,
                has_uv1: uv1_acc.is_some(),
            });
        }
        out.push(GltfMesh { name, primitives });
    }
    Ok(out)
}

fn parse_nodes_and_roots(
    root: &BTreeMap<String, JsonValue>,
    mesh_count: usize,
) -> Result<(Vec<GltfNode>, Vec<usize>), GltfError> {
    let nodes_arr = root
        .get("nodes")
        .and_then(JsonValue::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if nodes_arr.len() > MAX_NODES {
        return Err(GltfError::Oversized("too many nodes in GLB"));
    }
    let mut nodes = Vec::with_capacity(nodes_arr.len());
    let mut has_parent = vec![false; nodes_arr.len()];
    for (idx, nv) in nodes_arr.iter().enumerate() {
        let obj = nv
            .as_object()
            .ok_or_else(|| GltfError::InvalidSchema(format!("nodes[{idx}] must be an object")))?;
        let name = obj
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let mesh = match obj.get("mesh").and_then(|v| json_usize(Some(v))) {
            Some(mi) if mi < mesh_count => Some(mi),
            Some(mi) => {
                return Err(GltfError::OutOfBounds(format!(
                    "nodes[{idx}] mesh {mi} >= meshes.len() ({mesh_count})"
                )));
            }
            None => None,
        };
        let mut children = Vec::new();
        if let Some(ch_arr) = obj.get("children").and_then(JsonValue::as_array) {
            for cv in ch_arr {
                let ci = json_usize(Some(cv)).ok_or_else(|| {
                    GltfError::InvalidSchema(format!("nodes[{idx}] child index must be uint"))
                })?;
                if ci >= nodes_arr.len() || ci == idx {
                    return Err(GltfError::OutOfBounds(format!(
                        "nodes[{idx}] invalid child index {ci}"
                    )));
                }
                if has_parent[ci] {
                    return Err(GltfError::InvalidSchema(format!(
                        "nodes[{ci}] has multiple parents in glTF hierarchy"
                    )));
                }
                has_parent[ci] = true;
                children.push(ci);
            }
        }
        let local_matrix = if let Some(mat) = json_f32_array::<16>(obj.get("matrix")) {
            mat4_gltf_to_ok(mat)
        } else {
            let t = vec3_gltf_to_ok(
                json_f32_array::<3>(obj.get("translation")).unwrap_or([0.0, 0.0, 0.0]),
            );
            let r = quat_gltf_to_ok(
                json_f32_array::<4>(obj.get("rotation")).unwrap_or([0.0, 0.0, 0.0, 1.0]),
            );
            let s =
                scale_gltf_to_ok(json_f32_array::<3>(obj.get("scale")).unwrap_or([1.0, 1.0, 1.0]));
            mat4_from_trs(t, r, s)
        };
        let local_det_negative = mat4_det3(&local_matrix) < 0.0;
        nodes.push(GltfNode {
            name,
            mesh,
            children,
            local_matrix,
            local_det_negative,
        });
    }

    // Validate acyclic hierarchy and resolve active scene roots.
    let mut roots = Vec::new();
    if let Some(scenes) = root.get("scenes").and_then(JsonValue::as_array) {
        let active_scene = json_usize(root.get("scene")).unwrap_or(0);
        if let Some(sc_obj) = scenes.get(active_scene).and_then(JsonValue::as_object)
            && let Some(r_arr) = sc_obj.get("nodes").and_then(JsonValue::as_array)
        {
            for rv in r_arr {
                let ri = json_usize(Some(rv))
                    .ok_or_else(|| GltfError::InvalidSchema("scene root not uint".into()))?;
                if ri >= nodes.len() {
                    return Err(GltfError::OutOfBounds(format!(
                        "scene root {ri} >= nodes.len() ({})",
                        nodes.len()
                    )));
                }
                roots.push(ri);
            }
        }
    }
    if roots.is_empty() && !nodes.is_empty() {
        let mut is_child = vec![false; nodes.len()];
        for n in &nodes {
            for &c in &n.children {
                is_child[c] = true;
            }
        }
        for (i, &c) in is_child.iter().enumerate() {
            if !c {
                roots.push(i);
            }
        }
    }

    // Cycle check across every node in the file (including rootless cycles).
    let mut visit_state = vec![0u8; nodes.len()]; // 0 = unvisited, 1 = visiting, 2 = done
    for idx in 0..nodes.len() {
        check_acyclic(&nodes, idx, &mut visit_state)?;
    }

    Ok((nodes, roots))
}

fn check_acyclic(nodes: &[GltfNode], idx: usize, state: &mut [u8]) -> Result<(), GltfError> {
    if state[idx] == 1 {
        return Err(GltfError::InvalidSchema("glTF node hierarchy cycle".into()));
    }
    if state[idx] == 2 {
        return Ok(());
    }
    state[idx] = 1;
    for &c in &nodes[idx].children {
        check_acyclic(nodes, c, state)?;
    }
    state[idx] = 2;
    Ok(())
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = len_sq.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, GltfError> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or(GltfError::Truncated("u16 read out of bounds"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, GltfError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or(GltfError::Truncated("u32 read out of bounds"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

// ============================================================================
// Minimal Pure-Rust Deterministic JSON Parser (Zero Dependencies)
// ============================================================================

#[derive(Debug, Clone)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&Vec<JsonValue>> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|v| v as f32).filter(|v| v.is_finite())
    }
}

fn json_usize(v: Option<&JsonValue>) -> Option<usize> {
    let n = v?.as_f64()?;
    if n >= 0.0 && n.fract() == 0.0 && n <= (usize::MAX as f64) {
        Some(n as usize)
    } else {
        None
    }
}

fn json_u32(v: Option<&JsonValue>) -> Option<u32> {
    let n = v?.as_f64()?;
    if n >= 0.0 && n.fract() == 0.0 && n <= f64::from(u32::MAX) {
        Some(n as u32)
    } else {
        None
    }
}

fn json_f32_array<const N: usize>(v: Option<&JsonValue>) -> Option<[f32; N]> {
    let arr = v?.as_array()?;
    if arr.len() != N {
        return None;
    }
    let mut out = [0.0f32; N];
    for (i, item) in arr.iter().enumerate() {
        out[i] = item.as_f32()?;
    }
    Some(out)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

fn parse_json(src: &str) -> Result<JsonValue, GltfError> {
    let mut p = JsonParser {
        bytes: src.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value(0)?;
    p.skip_ws();
    // GLB pads JSON chunks with trailing ASCII spaces (0x20), already consumed by `skip_ws`.
    if p.pos != p.bytes.len() {
        return Err(GltfError::InvalidJson(format!(
            "unexpected trailing byte at offset {}",
            p.pos
        )));
    }
    Ok(val)
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, GltfError> {
        if depth > MAX_JSON_DEPTH {
            return Err(GltfError::InvalidJson("JSON nesting exceeds limit".into()));
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| GltfError::InvalidJson("unexpected EOF".into()))?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_lit(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_lit(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_lit(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(GltfError::InvalidJson(format!(
                "unexpected byte 0x{other:02X} at {}",
                self.pos
            ))),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, GltfError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(GltfError::InvalidJson(format!(
                "invalid literal at {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, GltfError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(GltfError::InvalidJson(format!(
                    "expected string key at {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(GltfError::InvalidJson(format!(
                    "expected ':' at {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(GltfError::InvalidJson(format!(
                        "expected ',' or '}}' at {}",
                        self.pos
                    )));
                }
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, GltfError> {
        self.pos += 1; // '['
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(out));
        }
        loop {
            let val = self.parse_value(depth)?;
            out.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(GltfError::InvalidJson(format!(
                        "expected ',' or ']' at {}",
                        self.pos
                    )));
                }
            }
        }
        Ok(JsonValue::Array(out))
    }

    fn parse_string(&mut self) -> Result<String, GltfError> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| GltfError::InvalidJson("unterminated escape".into()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(GltfError::InvalidJson("missing low surrogate".into()));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(GltfError::InvalidJson("invalid low surrogate".into()));
                            }
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            let ch = char::from_u32(cp).ok_or_else(|| {
                                GltfError::InvalidJson("invalid unicode scalar".into())
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                GltfError::InvalidJson("invalid unicode escape".into())
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(GltfError::InvalidJson(format!(
                            "unknown string escape at {}",
                            self.pos
                        )));
                    }
                }
            } else if b < 0x20 {
                return Err(GltfError::InvalidJson("unescaped control character".into()));
            } else {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] >= 0x20
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                {
                    self.pos += 1;
                }
                let seg = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| GltfError::InvalidJson("invalid UTF-8 in string".into()))?;
                out.push_str(seg);
            }
        }
        Err(GltfError::InvalidJson("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16, GltfError> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| GltfError::InvalidJson("truncated \\uXXXX escape".into()))?;
        self.pos += 4;
        let s = std::str::from_utf8(slice)
            .map_err(|_| GltfError::InvalidJson("non-ASCII hex escape".into()))?;
        u16::from_str_radix(s, 16).map_err(|_| GltfError::InvalidJson("invalid hex escape".into()))
    }

    fn parse_number(&mut self) -> Result<JsonValue, GltfError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| GltfError::InvalidJson("invalid number UTF-8".into()))?;
        let n: f64 = s
            .parse()
            .map_err(|_| GltfError::InvalidJson(format!("invalid number '{s}'")))?;
        if !n.is_finite() {
            return Err(GltfError::InvalidJson(format!("non-finite number '{s}'")));
        }
        Ok(JsonValue::Number(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::png::encode_rgba_png;

    fn pack_glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json_padded = json.as_bytes().to_vec();
        while !json_padded.len().is_multiple_of(4) {
            json_padded.push(b' ');
        }
        let mut bin_padded = bin.to_vec();
        while !bin_padded.len().is_multiple_of(4) {
            bin_padded.push(0);
        }
        let total = 12
            + 8
            + json_padded.len()
            + if bin_padded.is_empty() {
                0
            } else {
                8 + bin_padded.len()
            };
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION_2.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json_padded.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&json_padded);
        if !bin_padded.is_empty() {
            out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
            out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(&bin_padded);
        }
        out
    }

    #[test]
    fn gltf_basis_rotation_preserves_determinant_trs_matrix_and_ccw_winding() {
        let t_g = [1.5f32, 2.0, -3.0];
        let ang = 0.65f32;
        let q_g = [0.0, (ang * 0.5).sin(), 0.0, (ang * 0.5).cos()]; // +Y yaw in glTF -> +Z yaw in OpenKOR
        let s_g = [2.0f32, 3.0, 4.0];

        let m_g = mat4_from_trs(t_g, q_g, s_g);
        let m_via_conj = mat4_gltf_to_ok(m_g);
        let m_via_trs = mat4_from_trs(
            vec3_gltf_to_ok(t_g),
            quat_gltf_to_ok(q_g),
            scale_gltf_to_ok(s_g),
        );
        for i in 0..16 {
            assert!(
                (m_via_conj[i] - m_via_trs[i]).abs() < 1e-5,
                "mat4 mismatch at {i}: {} vs {}",
                m_via_conj[i],
                m_via_trs[i]
            );
        }
        assert!((mat4_det3(&m_via_conj) - 24.0).abs() < 1e-4);

        // CCW triangle in glTF XY plane facing +Z -> faces -Y in OpenKOR Z-up (det = +1).
        let v0 = vec3_gltf_to_ok([0.0, 0.0, 0.0]);
        let v1 = vec3_gltf_to_ok([1.0, 0.0, 0.0]);
        let v2 = vec3_gltf_to_ok([0.0, 1.0, 0.0]);
        let n = cross3(
            [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]],
            [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]],
        );
        assert!((n[0]).abs() < 1e-6 && (n[1] + 1.0).abs() < 1e-6 && (n[2]).abs() < 1e-6);
    }

    #[test]
    fn parse_valid_glb_with_nested_nodes_mirrored_scale_dual_uv_pbr_png_and_flat_normals() {
        let mut bin = Vec::new();
        // View 0: interleaved vertex buffer (stride 28: pos f32x3, uv0 u16x2 norm, uv1 f32x2, color u8x4 norm)
        let v0_off = bin.len();
        type RawVert = ([f32; 3], [u16; 2], [f32; 2], [u8; 4]);
        let verts_gltf: [RawVert; 3] = [
            ([0.0, 0.0, -1.0], [0, 0], [0.0, 0.0], [255, 128, 64, 255]),
            (
                [1.0, 0.0, -1.0],
                [65535, 0],
                [1.0, 0.0],
                [255, 255, 255, 255],
            ),
            (
                [0.0, 1.0, -1.0],
                [0, 65535],
                [0.0, 1.0],
                [64, 255, 128, 200],
            ),
        ];
        for (p, u0, u1, c) in verts_gltf {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
            for u in u0 {
                bin.extend_from_slice(&u.to_le_bytes());
            }
            for f in u1 {
                bin.extend_from_slice(&f.to_le_bytes());
            }
            bin.extend_from_slice(&c);
        }
        let v0_len = bin.len() - v0_off;
        // View 1: u8 indices [0, 1, 2]
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let i_off = bin.len();
        bin.extend_from_slice(&[0u8, 1, 2]);
        let i_len = 3usize;
        // View 2: embedded 2x2 PNG
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let png_off = bin.len();
        let png = encode_rgba_png(2, 2, &[200, 100, 50, 255].repeat(4)).unwrap();
        bin.extend_from_slice(&png);
        let png_len = png.len();

        let json = format!(
            r#"{{
              "asset": {{ "version": "2.0" }},
              "scene": 0,
              "scenes": [{{ "nodes": [0] }}],
              "nodes": [
                {{ "name": "Root", "translation": [0.0, 1.0, -2.0], "children": [1] }},
                {{ "name": "MirroredWheel", "mesh": 0, "scale": [-1.0, 1.0, 1.0] }}
              ],
              "meshes": [{{
                "name": "TriMesh",
                "primitives": [{{
                  "attributes": {{
                    "POSITION": 0,
                    "TEXCOORD_0": 1,
                    "TEXCOORD_1": 2,
                    "COLOR_0": 3
                  }},
                  "indices": 4,
                  "material": 0
                }}]
              }}],
              "materials": [{{
                "name": "CabMat",
                "doubleSided": true,
                "alphaMode": "MASK",
                "alphaCutoff": 0.4,
                "emissiveFactor": [0.2, 0.8, 0.3],
                "pbrMetallicRoughness": {{
                  "baseColorFactor": [0.9, 0.9, 0.9, 1.0],
                  "baseColorTexture": {{ "index": 0 }},
                  "metallicFactor": 0.25,
                  "roughnessFactor": 0.65
                }}
              }}],
              "textures": [{{ "source": 0 }}],
              "images": [{{ "bufferView": 2, "mimeType": "image/png" }}],
              "bufferViews": [
                {{ "buffer": 0, "byteOffset": {v0_off}, "byteLength": {v0_len}, "byteStride": 28 }},
                {{ "buffer": 0, "byteOffset": {i_off}, "byteLength": {i_len} }},
                {{ "buffer": 0, "byteOffset": {png_off}, "byteLength": {png_len} }}
              ],
              "accessors": [
                {{ "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 0, "byteOffset": 12, "componentType": 5123, "normalized": true, "count": 3, "type": "VEC2" }},
                {{ "bufferView": 0, "byteOffset": 16, "componentType": 5126, "count": 3, "type": "VEC2" }},
                {{ "bufferView": 0, "byteOffset": 24, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC4" }},
                {{ "bufferView": 1, "byteOffset": 0, "componentType": 5121, "count": 3, "type": "SCALAR" }}
              ]
            }}"#
        );
        let glb = pack_glb(&json, &bin);
        let scene = parse_glb(&glb).expect("valid GLB must parse");
        assert_eq!(scene.roots, vec![0]);
        assert_eq!(scene.nodes.len(), 2);
        // Root translation (0, 1, -2) glTF -> (0, +2, +1) OpenKOR Z-up
        assert!((scene.nodes[0].local_matrix[12] - 0.0).abs() < 1e-5);
        assert!((scene.nodes[0].local_matrix[13] - 2.0).abs() < 1e-5);
        assert!((scene.nodes[0].local_matrix[14] - 1.0).abs() < 1e-5);
        assert!(!scene.nodes[0].local_det_negative);
        assert!(scene.nodes[1].local_det_negative);

        let prim = &scene.meshes[0].primitives[0];
        assert!(prim.has_uv1);
        assert_eq!(prim.vertices.len(), 3);
        assert_eq!(prim.indices, vec![0, 1, 2]);
        // Position (0, 0, -1) glTF -> (0, +1, 0) OpenKOR Z-up; synthesized flat normal faces -Y
        assert!((prim.vertices[0].pos[1] - 1.0).abs() < 1e-5);
        assert!((prim.vertices[0].normal[1] + 1.0).abs() < 1e-5);
        assert!((prim.vertices[1].uv0[0] - 1.0).abs() < 1e-5);
        assert_eq!(prim.vertices[0].color, [255, 128, 64, 255]);

        assert_eq!(scene.textures.len(), 1);
        assert_eq!(scene.textures[0].width, 2);
        assert_eq!(&scene.textures[0].rgba[0..4], &[200, 100, 50, 255]);
        let mat = &scene.materials[0];
        assert!(mat.double_sided);
        assert_eq!(mat.alpha_mode, GltfAlphaMode::Mask { cutoff: 0.4 });
        assert!((mat.metallic_factor - 0.25).abs() < 1e-5);
        assert!((mat.roughness_factor - 0.65).abs() < 1e-5);
        assert_eq!(mat.emissive_factor, [0.2, 0.8, 0.3]);
    }

    #[test]
    fn hostile_truncated_sparse_draco_and_oob_glbs_fail_with_typed_errors() {
        assert!(matches!(
            parse_glb(&[0, 1, 2]),
            Err(GltfError::Truncated(_))
        ));
        assert!(matches!(
            parse_glb(&[0u8; 16]),
            Err(GltfError::InvalidHeader(_))
        ));

        // Draco required extension -> UnsupportedFeature
        let draco = pack_glb(
            r#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"]}"#,
            &[],
        );
        assert!(matches!(
            parse_glb(&draco),
            Err(GltfError::UnsupportedFeature(_))
        ));

        // Sparse accessor -> UnsupportedFeature
        let sparse = pack_glb(
            r#"{"asset":{"version":"2.0"},"accessors":[{"componentType":5126,"count":3,"type":"VEC3","sparse":{"count":1}}]}"#,
            &[],
        );
        assert!(matches!(
            parse_glb(&sparse),
            Err(GltfError::UnsupportedFeature(_))
        ));

        // Out-of-bounds bufferView -> OutOfBounds
        let oob = pack_glb(
            r#"{"asset":{"version":"2.0"},"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":999}]}"#,
            &[0u8; 16],
        );
        assert!(matches!(parse_glb(&oob), Err(GltfError::OutOfBounds(_))));

        // Invalid JSON -> InvalidJson
        let bad_json = pack_glb("{not valid json", &[]);
        assert!(matches!(
            parse_glb(&bad_json),
            Err(GltfError::InvalidJson(_))
        ));

        // Node hierarchy cycle -> InvalidSchema
        let cycle = pack_glb(
            r#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"children":[1]},{"children":[0]}]}"#,
            &[],
        );
        assert!(matches!(
            parse_glb(&cycle),
            Err(GltfError::InvalidSchema(_))
        ));

        // Rootless cycle (no scenes array -> roots would be empty) -> InvalidSchema
        let rootless_cycle = pack_glb(
            r#"{"asset":{"version":"2.0"},"nodes":[{"children":[1]},{"children":[0]}]}"#,
            &[],
        );
        assert!(matches!(
            parse_glb(&rootless_cycle),
            Err(GltfError::InvalidSchema(_))
        ));

        // Shared-parent DAG (duplicate child ref) -> InvalidSchema (prevents 2^N stack blowup)
        let dup_child = pack_glb(
            r#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"children":[1,1]},{}]}"#,
            &[],
        );
        assert!(matches!(
            parse_glb(&dup_child),
            Err(GltfError::InvalidSchema(_))
        ));
        let shared_parent = pack_glb(
            r#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[0,1]}],"nodes":[{"children":[2]},{"children":[2]},{}]}"#,
            &[],
        );
        assert!(matches!(
            parse_glb(&shared_parent),
            Err(GltfError::InvalidSchema(_))
        ));

        // Omitted-bufferView POSITION accessor with huge count -> Oversized before allocation
        let huge_verts = pack_glb(
            r#"{"asset":{"version":"2.0"},"accessors":[{"componentType":5126,"count":500000000,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#,
            &[],
        );
        assert!(matches!(
            parse_glb(&huge_verts),
            Err(GltfError::Oversized(_))
        ));

        // Shared-image texture cloning exceeding MAX_TOTAL_TEXTURE_BYTES -> Oversized
        let big_png = crate::png::encode_rgb_png(1024, 1024, &vec![0u8; 1024 * 1024 * 4])
            .expect("encode 1024x1024 solid png");
        let mut tex_entries = String::new();
        for i in 0..33 {
            if i > 0 {
                tex_entries.push(',');
            }
            tex_entries.push_str(r#"{"source":0}"#);
        }
        let tex_bomb_json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}}],"images":[{{"bufferView":0,"mimeType":"image/png"}}],"textures":[{tex_entries}]}}"#,
            big_png.len(),
            big_png.len()
        );
        let tex_bomb = pack_glb(&tex_bomb_json, &big_png);
        assert!(matches!(parse_glb(&tex_bomb), Err(GltfError::Oversized(_))));
    }

    #[test]
    fn gltf_parses_exported_retail_zil_glb_with_exact_zup_roundtrip() {
        let Some(path) = std::env::var_os("OPENKOR_TEST_GLB") else {
            return;
        };
        let bytes = std::fs::read(&path).expect("read exported retail GLB");
        let scene = parse_glb(&bytes).expect("parse exported retail ZilCab GLB");
        assert!(scene.nodes.len() >= 15);
        assert!(scene.textures.len() >= 10);
        let wheel = scene
            .nodes
            .iter()
            .find(|n| n.name == "Wheel")
            .expect("Wheel pivot node");
        // Retail ZilRuleSpace translation in OpenKOR Z-up: (0.0, 1.225, -0.735).
        assert!((wheel.local_matrix[12] - 0.0).abs() < 1e-3);
        assert!((wheel.local_matrix[13] - 1.225).abs() < 1e-3);
        assert!((wheel.local_matrix[14] - (-0.735)).abs() < 1e-3);
        let w0 = scene
            .nodes
            .iter()
            .find(|n| n.name == "Wiper0")
            .expect("Wiper0 pivot node");
        assert!((w0.local_matrix[12] - (-0.6)).abs() < 1e-3);
        assert!((w0.local_matrix[13] - 1.8971).abs() < 1e-3);
        assert!((w0.local_matrix[14] - (-0.6809)).abs() < 1e-3);
    }
}
