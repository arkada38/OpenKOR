# rust-math-core Specification

## Purpose

Provides the zero-dependency, `#![forbid(unsafe_code)]` pure-Rust 3D linear algebra and scalar math library (`Vec3`, `DVec3`, `Mat3x4`, `Plane`, little-endian byte codecs) powering both future Rust subsystems and the transitional C++ `vecmath.cpp` module via aliasing-safe `legacy-ffi` exports.

## Requirements

### Requirement: Pure-Rust 3D vector primitives with exact normalization and angle semantics
`crates/openkor-math` SHALL provide `#![forbid(unsafe_code)]`, zero-dependency `Vec3` (`f32`) and `DVec3` (`f64`) types with idiomatic operators, `f64`-accumulated dot/cross/length operations, `1e-5` normalization and near-equality thresholds, and spherical `to_angles` conversion matching engine behavior.

#### Scenario: Short vector normalization distinguishes functional and in-place variants
- **WHEN** `Vec3::normalized()` and `Vec3::normalize_in_place()` are called on a vector with length `< 1e-5` (or `NaN`)
- **THEN** `normalized()` returns `Vec3::ZERO`, while `normalize_in_place()` leaves the vector components unchanged

#### Scenario: Spherical angle conversion handles poles and negative Y hemisphere
- **WHEN** `Vec3::to_angles()` is called for `+Z`, `-Z`, `+X`, `+Y`, and `-Y` directions
- **THEN** poles within `0.001` radians of `0` or `π` yield `azimuth = 0.0`, and vectors with `y < 0` wrap azimuth into `(π, 2π]` via `6.2831852 - azimuth`

### Requirement: Pure-Rust 3x4 row-major transform matrix preserving row-vector conventions
`crates/openkor-math` SHALL provide `Mat3x4` storing 3 rotation rows and 1 translation row with row-vector transforms (`v' = v * M`), exact engine rotation handedness (`rotation_x`/`y`/`z`), `look_at`, `cofactor`, `determinant`, `inverse`, `transpose_rotation` (preserving translation), and 3×3 row/column helpers (zeroing translation).

#### Scenario: Matrix multiplication and inverse satisfy identity round-trip
- **WHEN** a non-singular combined rotation, scale, and translation `Mat3x4` is multiplied by `Mat3x4::inverse()`
- **THEN** the product matches `Mat3x4::IDENTITY` within floating-point tolerance and transforming a point by `M` then `M^-1` recovers the original point

#### Scenario: Rotation transpose preserves translation while 3x3 helpers zero translation
- **WHEN** `Mat3x4::transpose_rotation()` and `Mat3x4::scale_columns()` / `add_rows()` / `sub_rows()` / `scale_rows()` are called on matrices with non-zero translation
- **THEN** `transpose_rotation()` transposes only the upper 3×3 block and keeps translation unchanged, while the 3×3 row/column helpers set translation to `(0, 0, 0)`

#### Scenario: Arbitrary-axis roll matrix returns identity for near-zero direction
- **WHEN** `Mat3x4::look_at(pos, dir, roll)` is called with a near-zero direction (`|dir| < 1e-5`) vs a unit direction
- **THEN** near-zero direction returns `Mat3x4::IDENTITY`, and a valid direction produces a roll transformation of `roll` radians around axis `(pos, dir)`

### Requirement: Pure-Rust plane construction, transformation, and segment intersection
`crates/openkor-math` SHALL provide `Plane` (`n · p + d = 0`) with `from_points`, `transform`, and `intersect_segment` returning a typed `PlaneIntersection` (`Parallel`, `Inside(Vec3)`, `Outside(Vec3)`).

#### Scenario: Degenerate triangle falls back to default downward normal
- **WHEN** `Plane::from_points(a, b, c)` is called with collinear points whose cross-product length is `< 1e-4`
- **THEN** the plane normal defaults to `(0.0, -1.0, 0.0)` and `d = -(n · a)`

#### Scenario: Segment intersection classifies parallel, interior, exterior, and endpoint hits
- **WHEN** `Plane::intersect_segment(p0, p1)` evaluates segments parallel to the plane (`|n · dir| < 1e-5`), crossing strictly between `p0` and `p1`, hitting an endpoint (`p0` or `p1`), or intersecting outside the segment
- **THEN** parallel returns `Parallel`, strictly interior returns `Inside(hit)`, and exterior or endpoint hits return `Outside(hit)` with `hit` populated

### Requirement: Explicit little-endian byte codecs for binary math types
`Vec3`, `Mat3x4`, and `Plane` SHALL provide `from_le_bytes` and `to_le_bytes` helpers (`[u8; 12]`, `[u8; 48]`, `[u8; 16]`) using explicit little-endian `f32` encoding independent of host endianness or struct padding.

#### Scenario: Little-endian serialization round-trips bit-identically
- **WHEN** `Vec3`, `Mat3x4`, and `Plane` values are encoded with `to_le_bytes()` and decoded with `from_le_bytes()`
- **THEN** all decoded `f32` component bit patterns match the original values identically

### Requirement: Aliasing-safe C-ABI delegation for transitional `vecmath.cpp` and `test_vecmath`
`crates/legacy-ffi` SHALL expose `#[repr(C)]` POD math structs (`Ht2Vec3`, `Ht2Mat3x4`, `Ht2Plane`) and non-unwinding `extern "C"` functions backing `src/engine/vecmath.cpp` safely even when `out` aliases an input pointer, and `CMakeLists.txt` SHALL register `test_vecmath` in `ctest` across all active 64-bit targets.

#### Scenario: Aliased in-place FFI calls produce identical results to non-aliased calls
- **WHEN** `Matrix_Multiply(&a, &a, &b)`, `Matrix_Inverse(&m, &m)`, `Matrix_TransposeTo(&m, &m)`, or `Vec3_Cross(&v, &v, &w)` is invoked via `vecmath.h` in `test_vecmath`
- **THEN** the aliased output matches the non-aliased reference result with zero memory corruption

#### Scenario: C++ `test_vecmath` and regression oracle pass across all active 64-bit targets
- **WHEN** `ctest` and `tools/run_scenarios.py` execute on Windows (`ARM64`, `ARM64-dbg`, `x64`) and WSL2 Linux (`ARM64`)
- **THEN** `test_vecmath`, `cargo_test`, `rust_audit`, and all 3 headless oracle scenarios pass with zero divergence
