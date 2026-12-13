# rust-script Specification

## Purpose

Pure-Rust headless scripting subsystem (`crates/openkor-script`) providing retail Scheme value/number/BigInt/Rational arithmetic, Knuth subtractive SDTE stream cipher, S-expression reader and writer with CP1251↔UTF-8 I/O boundaries, retail error/message formatting, polynomial/B-spline/road-curve/polyline/bounded-step geometry, 4-byte-aligned save-chunk/`.way` binary road-index parsing, pure-Rust Scheme CEK evaluator VM with all 107 built-in natives and thin `ScriptHost` trait seam, bridged via `crates/legacy-ffi` to `src/script/` and verified differentially by `test_script`.

## Requirements

### Requirement: Pure-Rust Headless Script Crate Layering and Safety
The `crates/openkor-script` crate SHALL declare `#![forbid(unsafe_code)]`, inherit workspace lints, depend strictly on `openkor-math`, `openkor-formats`, `openkor-vfs`, and `openkor-road` (re-exporting `poly` and `curve` from `openkor-road`), keep internal strings UTF-8 with CP1251 conversion exclusively via `openkor-formats::cp1251` at I/O boundaries, forbid stdout/stderr printing, randomized hash iteration, legacy identifiers, and direct OS filesystem I/O, and compile across Windows, Linux, macOS, and Android.

#### Scenario: Workspace safety, layering, and audit gates pass with openkor-script
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and `python tools/rust_audit.py` run
- **THEN** `openkor-script` compiles with zero warnings, declares `#![forbid(unsafe_code)]`, depends only on `openkor-math`, `openkor-formats`, `openkor-vfs`, and `openkor-road`, re-exports `poly` and `curve` without breaking callers, and reports zero audit violations

### Requirement: Knuth Subtractive RNG and SDTE Stream Cipher Parity
`crates/openkor-script` SHALL implement the 55-word Knuth subtractive generator (`DEFAULT_SEED = 161803398`, `SDTE_SEED = 0x5cb0`, `index1 = 0`, `index2 = 31`), detect the 4-byte `"SDTE"` header, and XOR-decipher/encipher byte streams matching `FilePort_ReadHeader`, `CipherReader_Peek`, `SubtractiveRng_Init`, and `NatvalInit_49e760`.

#### Scenario: Subtractive RNG initialization and SDTE stream decryption match retail
- **WHEN** the RNG initializes with `161803398` and `0x5cb0` and deciphers plain text, empty/`< 4`-byte streams, `"SDTE"`-only 4-byte streams, and `"SDTE"`-prefixed buffers across multi-chunk reads
- **THEN** the 55-word state, wrapped indices, header classification, and deciphered bytes match `src/script/values.cpp`, `src/script/native_values.cpp`, and byte-for-byte

### Requirement: Arbitrary-Precision BigInt and Rational Conversion Parity
`crates/openkor-script` SHALL implement signed base-65536 `BigInt` (`from_i32`, `from_u32`, `negate`, `cmp_magnitude`, `add_signed`, `mul`, `mul_i32`, `shift`, `div_small`, Knuth Algorithm D `div_mod`/`quotient`, binary `gcd`, `MAX_LIMBS = 32763`, bit-by-bit `to_f64` with `0x7fdfffffffffffff` → `±inf`) and `Rational` (`reduce` rejecting zero denominator, `to_f64` remainder loop matching `Rational_ToDouble`).

#### Scenario: BigInt operations, limb/overflow limits, and Rational_ToDouble match retail
- **WHEN** `BigInt` and `Rational` run on zero, negative, `i32::MIN`, multi-limb division, binary GCD, overflow past `0x7fdfffffffffffff`, `> 32763` limb range error, zero-denominator error, and repeating fractions
- **THEN** limbs, signs, GCDs, reduced fractions, errors, and IEEE-754 `f64` bits match `src/script/runtime.cpp`, `src/script/values.cpp`, and (`BigInt_Gcd`)

### Requirement: Retail Complex ScriptNumber Arithmetic, Comparisons, and Formatting Parity
`crates/openkor-script` SHALL represent `ScriptNumber { re: f64, im: f64, inexact: bool }` matching bit-0 `inexact` polarity, implement complex `add`/`sub`/`mul`/`div`, retail x87 NaN comparisons (`eq`/`le`/`lt` true on `NaN`, `ne`/`gt`/`ge` false on `NaN`), `is_real` (`im == 0.0 || im.is_nan()`), `to_i32_trunc`, and `format_script` (`#i`, `%g`, `#` exponent marker, nonzero non-NaN `@im`).

#### Scenario: Complex math, NaN comparisons, and Number_Write match
- **WHEN** `ScriptNumber` ops and `format_script` run on integers, floats, complex values, exact vs inexact (`flags & 1`), `-0.0`, `NaN`, `±inf`, and scientific exponents (including `(1e6, 2.0) -> "1##e+06@2"` and `(1e6, 1e6) -> "1##e+06@1e+06"`)
- **THEN** arithmetic, comparison results, `is_real`, truncated ints, and formatted text match (–)

### Requirement: Scheme Character Classification, Symbol Matching, and Error Table Formatting Parity
`crates/openkor-script` SHALL classify spaces (`(c as u8) <= 32`), space-or-EOF (`c <= 32 || c == -1`), and the 19 retail symbol punctuation chars, perform ASCII case-insensitive symbol equality, format all 34 errors (`g_msgs670a7c`) with severity letters (`I`/`W`/`E`/`F`/`?`) and all 34 VM messages (`g_msgs670e08`), and format reader caret error lines.

#### Scenario: Character predicates, symbol matching, and error/message formatting match retail
- **WHEN** character predicates test `0..=255` and `-1`, symbol matching compares mixed-case ASCII and CP1251-decoded UTF-8 strings, and error/message formatters run across `0..34` codes, severities (`-1`, `0`, `1`, `255`, `256`, `512`, `768`), and out-of-range bounds
- **THEN** results match with safe NUL-terminated truncation and out-of-range guards

### Requirement: Scheme S-Expression Reader and Writer with CP1251 I/O Boundary Parity
`crates/openkor-script` SHALL parse plain and `"SDTE"`-ciphered Scheme S-expressions from byte slices, line-buffered byte streams, and `openkor_vfs::Vfs` into UTF-8 `Datum` trees with bounded iterative list parsing and safe termination on malformed/EOF input, and serialize `Datum` trees back to CP1251 bytes matching `Sch_Write`.

#### Scenario: Retail S-expressions, CP1251 strings, numbers, and malformed inputs match retail safely
- **WHEN** the reader parses nested/dotted lists, vectors, CP1251 Cyrillic strings, `;` and retail `#|...|#` comments, `'`, `` ` ``, `,`, `,@`, `#\x`/`#\space`/`#\newline` (and partial `#\n`/`#\s`), `#t`/`#f`, complex/rational/radix numbers (including `+i`/`-i`/`+.5` as symbols, `3-i -> 3+0i`, `3@4`, `#` wildcard digits, and `'A'..'F' -> 0..5`), and malformed/EOF/deep/huge-exponent inputs, and the writer serializes `Datum` trees
- **THEN** valid parsed values, error diagnostics/caret lines, and `Sch_Write` CP1251 round-trips match, while malformed/EOF/huge-exponent inputs terminate cleanly without hanging or stack overflow

### Requirement: Scalar and Vector Polynomial and B-Spline Geometry Parity
`crates/openkor-script` SHALL re-export highest-first scalar `Poly` (up to 24 `f64` coeffs) and `VecPoly` (up to 24 `openkor_math::DVec3` coeffs) from `crates/openkor-road::poly` with Horner eval, add, mul, scale, reciprocal divide, derivative, integral, Horner composition, squared derivative, Chebyshev `sqrt(f(x))` fit, 3-step Newton `find_min`, `distance_sq`, Cox-de Boor `basis`, `spline_pieces`, and cubic `bline_from_points` using `openkor_math::safe_sqrt`.

#### Scenario: Polynomial algebra, Chebyshev fit, Newton minimization, and cubic B-splines match
- **WHEN** `Poly`, `VecPoly`, `chebyshev_fit`, `find_min`, `distance_sq`, `spline_pieces`, and `bline_from_points` run on linear, quadratic, cubic, empty, degenerate, NaN, and capacity-boundary inputs
- **THEN** coefficients, evaluated points, minima, and spline pieces match `src/script/runtime.cpp` and without out-of-bounds panics or infinite recursion

### Requirement: Road Curve, Polyline, and Bounded-Step Parity
`crates/openkor-script` SHALL re-export `RoadCurve` (`construct`, `reverse`, `arc_diff`, `advance`, `nearest_to`), polyline queries (`bounding_sphere`, `reverse`, `length`, `distance`, `path_step_index`, `road_nearest_on`), and `bounded_step` from `crates/openkor-road::curve`, preserving retail bounding-sphere culling, 6-step secant advancement, unconditional `road_nearest_on` post-loop rescale, NaN/endpoint clamping, and `openkor_math::safe_sqrt`.

#### Scenario: Curve construction, reversal, advancement, polyline nearest-point, and bounded step match retail
- **WHEN** `RoadCurve`, polyline helpers, and `bounded_step` run across multi-segment roads, reversed spans, endpoint/interior projections, `found == 0` rescales, out-of-sphere rejections, short slices, and NaN/boundary deltas
- **THEN** arc lengths, advanced parameters, nearest distances/indices/fractions, bounding spheres, and clamped step outputs match `src/script/runtime.cpp` and

### Requirement: 4-Byte-Aligned Save Chunk Framing and Binary Way Road-Index Parser Parity
`crates/openkor-script` SHALL implement 4-byte-aligned chunk framing (`aligned_size`, `pad_len`, `ChunkReader`, `ChunkWriter`) and a `.way` binary road-index parser (`parse_way_bytes`, `parse_way_vfs`) over `WTWR`/`MNAM`/`GDAT`/`GROM`/`RNAM`/`RNOD`/`NNAM`/`POSN`/`ORTN`/`FLAG`/`RSEG`/`ATTR`/`RTEN`/`VDAT`/`WDTH` chunks with CP1251→UTF-8 via `openkor-formats::cp1251`, `bytes_consumed` reporting, optional `RTEN`, and typed `WayError` bounds checks.

#### Scenario: Retail .way chunks, CP1251 strings, and malformed/truncated inputs parse safely
- **WHEN** `parse_way_bytes` and `parse_way_vfs` parse `WTWR`, standalone `GDAT`, and unknown-root streams with CP1251 names, `POSN`/`ORTN`/`FLAG` nodes, multi-`ATTR`/optional-`RTEN`/`VDAT`/`WDTH` segments, 4-byte padding, trailing bytes, and truncated/negative-size/misaligned/missing-`ATTR` chunks
- **THEN** valid files decode identical map names, rooms, node transforms/flags, segment attributes/points/widths, and `bytes_consumed` to `Rt_ReadRoads`/`SaveBlock_Read`, while malformed inputs return typed errors without panicking or OOM

### Requirement: Sound Script FFI Bridge, Script Bridge Split, and Differential CTest Target
`crates/legacy-ffi/src/script.rs` and `openkor_ffi.h` SHALL expose only actively-called non-unwinding `extern "C"` exports (`rng`/`sdte`, `number_to_i32`, `ascii_eq_nocase`, `format_error_text`, `read_datum`, `2e-2` geometry/save/`.way`, `2e-3b` VM) using C primitives, `#[repr(C)]` PODs, `ptr::write` outputs, raw-field reads, symmetric alloc/free, and paired layout asserts; `runtime.cpp` SHALL delegate geometry/framing/`.way`; `script_bridge.cpp` SHALL keep only live shims.

#### Scenario: test_script, test_terrain_script, and full regression oracle pass across all active 64-bit targets
- **WHEN** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `python tools/rust_audit.py`, `ctest --output-on-failure` on Windows ARM64/x64/ARM64-dbg and Linux ARM64, and sequential `tools/run_scenarios.py` (`arm64`, `x64`, `.pl1` `arm64 -> x64` round-trip) run
- **THEN** `test_script` links all 6 core `src/script/*.cpp` units without `script_bridge.cpp`, verifies Stage `2e-1`/`2e-2`/`2e-3b` parity (including exact IEEE-754 reader bits, VM FFI, `Sch_Construct`, and `Sch_Destruct` ring cleanup), `test_terrain_script` and `test_phase7b_pointers` stay green, `rust_audit.py` reports 0 violations, and all oracle gates pass with no `crash.txt`

### Requirement: Script VM FFI Bridge and C++ Evaluator Delegation
`crates/legacy-ffi` SHALL expose opaque `Ht2ScriptVm`, `Ht2ScriptVmDiagCb`, and `openkor_script_vm_new`/`free`/`eval` reusing `Ht2OwnedBytes`/`openkor_free_bytes` (tri-state `1`/`0`/`-1`, CP1251↔UTF-8, `ptr::write` outputs, no host file I/O); `eval_bytes` SHALL reset stale `aborted`; `Sch_Construct` SHALL delegate to Rust; and obsolete Stage `2e-1` wrappers plus dead C++ VM/natives/writer/bridge code SHALL be deleted with `PureCall` in live vtables.

#### Scenario: VM FFI bridge, Sch_Construct delegation, and C++ cleanup preserve runtime and test parity
- **WHEN** C++ invokes `openkor_script_vm_new`/`eval`/`free` (CP1251, `"SDTE"`, multi-call persistence, abort-then-empty, reader diagnostics, runtime limits, `out_written == null`, uninit `out_written`, invalid args), `Sch_Construct` runs with missing/empty/`"SDTE"`/error `init.sch`, and `ai_world.cpp` loads `.sch`/`.way`
- **THEN** `Sch_Write` CP1251 bytes, tri-state return codes, and diagnostics match `openkor-script`, invalid args fail safely without UB or `/RTCsu` traps, `Sch_Destruct` frees `head1` ring items cleanly, and zero obsolete FFI wrappers or dead C++ VM/native routines remain

### Requirement: Pure-Rust Scheme CEK Evaluator VM, Lexical Environments, and Continuations
`crates/openkor-script` SHALL provide an arena-owned iterative CEK `ScriptVm` with deterministic `BTreeMap` ASCII case-insensitive scopes, all 9 retail special forms (`lambda`, `begin`, `define`, `if`, `quote`, `set!`, `eval`, `call-with-current-continuation`, `apply`), `internal-macro-expand` top-level eval, first-class continuations, runtime `Sch_Write` formatting with cycle/depth guards, and step/frame caps without cycle leaks or `unsafe`.

#### Scenario: Special forms, closures, continuations, determinism, and safety caps match retail
- **WHEN** `ScriptVm` evaluates `lambda` (fixed, rest, dotted params), `begin`, `define` (value and shorthand closure), `if` (only `#f` falsy), `quote`, `set!`, `eval` in `scheme-report-environment`/`null-environment`/`interaction-environment`, `call/cc` escape and multi-shot re-entry, `apply` spreading, custom `internal-macro-expand`, circular `write`, and runaway loops/recursion
- **THEN** results, `home-directory` default (`".\\"`), deterministic `BTreeMap` binding order, and CP1251 `Sch_Write` outputs match `evaluator.cpp`/, while cycles and runaway loops terminate cleanly without leaking or overflowing the stack

### Requirement: Complete Retail 107 Built-in Natives Dispatch and Parity
`crates/openkor-script` SHALL register and dispatch all 107 retail natives from `k_schNatives` (equivalence, boolean, pair/list, symbol, char, string, vector, procedure, env, port, complex math/comparisons, `number->string`/`string->number`, `exception`, `internal-macro-expand`, and 28 retail numeric stubs including `quotent`, `reminder`, `make-rectangilar`, 1-arg `expt`/`make-polar`, `integer?` -> `#f`, and `eof-object?` true on non-chars).

#### Scenario: All 107 built-in natives match retail semantics, CP1251 boundaries, and error asymmetry
- **WHEN** Scheme code invokes all 107 natives on valid inputs, CP1251 strings/chars/files, `(-)`/`()`, `(=)`/`(= "x")`, exact/inexact and NaN comparisons, `number->string`/`string->number`, mutators, 1-arg `expt`/`make-rectangilar`/`make-polar`, silent-`Nil`/`#f` wrong types (`char->integer`, `string-length`, `char=?`), message-emitting errors (1/10/15/21/23/33), and `make-vector`/`make-string` step-budget caps
- **THEN** results, mutations, exception payloads, and diagnostics match `natives.cpp`/ while fixing the C++ `SchEmbd_Copy`, `Nat_NumberToString`, and 64-bit offset bugs

### Requirement: Thin ScriptHost Trait Seam for VFS Ports, Diagnostics, and Stage 4 Host Natives
`crates/openkor-script` SHALL define a pure-Rust `ScriptHost` trait using opaque `u32` port handles for VFS/file/stdio I/O (auto `"SDTE"` decryption once at open, CP1251↔UTF-8 via `openkor-formats::cp1251`, unread-byte queue preserving same-line `read`/`read-char`), diagnostics, and Stage 4 `register_host_native`/`call_host_native`, plus `NullHost` and `VfsHost<'a, V: Vfs + ?Sized>` without direct OS filesystem I/O.

#### Scenario: VfsHost, NullHost, unread-buffered ports, and custom host natives work across 4 OS targets
- **WHEN** `ScriptVm` runs with `VfsHost` reading plain and `"SDTE"` CP1251 files via `openkor_vfs::Vfs::read`, performing same-line `(read p)` followed by `(read p)` or `(read-char p)`, writing via `write`/`write-char`, capturing diagnostics, and invoking a custom host native registered via `register_host_native`
- **THEN** `"SDTE"` decrypts exactly once without losing buffered line bytes, CP1251↔UTF-8 round-trips cleanly, `input-port?`/`output-port?`/EOF/close work accurately, and `call_host_native` exchanges typed VM values without FFI callback explosion
