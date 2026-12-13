#![forbid(unsafe_code)]

//! Pure-Rust headless scripting subsystem for Hard Truck 2: King of the Road (`OpenKOR`).
//!
//! - [`rng`]: 55-word Knuth subtractive RNG and `"SDTE"` `.sch` stream cipher.
//! - [`bigint`]: Arbitrary-precision base-65536 `BigInt` and reduced `Rational`.
//! - [`number`]: Retail complex `ScriptNumber` arithmetic, comparisons, and `%g` formatting.
//! - [`errors`]: 34-entry internal error and VM message tables plus reader error lines.
//! - [`datum`]: UTF-8 S-expression `Datum` AST, character predicates, and ASCII case-insensitive matching.
//! - [`reader`]: Line-buffered Scheme reader (`SliceSource`, `SdteSource`, `openkor_vfs::Vfs`) with CP1251→UTF-8 boundary.
//! - [`writer`]: Retail `Sch_Write` serializer with UTF-8→CP1251 byte output boundary.
//! - [`poly`]: Scalar `Poly`, vector `VecPoly`, Chebyshev fit, Newton minimization, and Cox-de Boor B-splines.
//! - [`curve`]: `RoadCurve`, polyline geometry queries, and `bounded_step`.
//! - [`way`]: 4-byte-aligned save chunk framing and `.way` binary road-index parser (`openkor_vfs::Vfs` + CP1251).
//! - [`host`]: Thin [`ScriptHost`] trait seam (`NullHost`, `VfsHost`) for VFS/file/stdio ports, diagnostics, and Stage 4 host natives.
//! - [`vm`]: Arena-owned iterative CEK [`ScriptVm`], deterministic `BTreeMap` lexical scopes, 9 special forms, continuations, and `Sch_Write`.
//! - [`natives`]: Deterministic registration and dispatch of all 107 retail built-in Scheme natives.

pub mod bigint;
pub mod datum;
pub mod errors;
pub mod host;
pub mod natives;
pub mod number;
pub mod reader;
pub mod rng;
pub mod vm;
pub mod way;
pub mod writer;

pub use openkor_road::{curve, poly};

pub use bigint::{BigInt, MAX_LIMBS, Rational, ScriptMathError};
pub use curve::{
    CURVE_SAMPLE_STEP, RoadCurve, bounded_step, path_step_index, points_bounding_sphere,
    points_distance, points_length, points_reverse, road_nearest_on, road_nearest_sphere_culled,
};
pub use datum::{
    Datum, ascii_cmp_nocase, ascii_eq_nocase, is_space, is_space_or_eof, is_symbol_char,
};
pub use errors::{
    ERROR_TABLE, MESSAGE_TABLE, format_error_text, format_message_text, format_reader_error_line,
    format_reader_error_line_bytes, severity_char,
};
pub use host::{MemoryInputPort, NullHost, ScriptHost, VfsHost, VmDiagnostic, VmDiagnosticKind};
pub use natives::{BUILTIN_NATIVES, NativeId};
pub use number::{NumberCmpOp, ScriptNumber};
pub use poly::{
    BLine, MAX_POLY_COEFFS, PI_RETAIL, Poly, VecPoly, bline_from_points, spline_pieces,
};
pub use reader::{
    ByteSource, MAX_NESTING_DEPTH, ScriptDiagnostic, ScriptDiagnosticKind, ScriptReader,
    SdteSource, SliceSource, parse_number_bytes, parse_number_bytes_with, read_all_from_bytes,
    read_all_from_vfs, read_datum_from_bytes,
};
pub use rng::{
    DEFAULT_SEED, SDTE_MAGIC, SDTE_SEED, STATE_LEN, SubtractiveRng, decrypt_sdte_slice,
    encrypt_sdte_slice, is_sdte_header,
};
pub use vm::{
    ClosureId, ContId, DEFAULT_MAX_FRAMES, DEFAULT_MAX_STEPS, EnvId, HostProcId, PairId, PortId,
    ScriptVm, SpecialForm, StrId, SymId, Value, VecId, WriteOptions,
};
pub use way::{
    ChunkHeader, ChunkReader, ChunkWriter, WayError, WayFile, WayNode, WayParseResult, WayRoom,
    WaySegment, aligned_size, pad_len, parse_way_bytes, parse_way_vfs,
};
pub use writer::{write_datum_cp1251, write_datum_utf8};
