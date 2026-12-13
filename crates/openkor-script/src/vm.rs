//! Arena-owned iterative CEK Scheme VM, deterministic `BTreeMap` lexical environments,
//! 9 retail special forms, first-class continuations, and runtime `Sch_Write` serializer.
//!
//! Mirrors `src/script/evaluator.cpp` (`Sch_Construct`, `Sch_EvalTop`, `Sch_Run`,
//! `Sch_EvalNext`, `Closure_Apply`, `Define_Step`, `Set_Step`, `If_Step`, `Lambda_Step`,
//! `Quote_Step`, `Eval_Step`, `CallCC_Step`, `Apply_SpreadStep`, `Frame_StepSequence`,
//! `Continuation_Resume`) and `src/script/values.cpp` (`Sch_Write`) without `unsafe`,
//! `HashMap`, or reference-cycle leaks.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use openkor_formats::cp1251::{byte_to_utf16, encode_cp1251};

use crate::datum::{Datum, ascii_eq_nocase};
use crate::errors::{format_error_text, format_message_text};
use crate::host::{ScriptHost, VmDiagnostic, VmDiagnosticKind};
use crate::natives::{NativeId, apply_native, register_builtin_natives};
use crate::number::ScriptNumber;
use crate::reader::{ByteSource, ScriptReader, SdteSource, SliceSource};
use crate::writer::{
    write_caret_line, write_char_literal, write_escaped_string, write_symbol_literal,
};

/// Default per-evaluation step budget (also charged by container allocations).
pub const DEFAULT_MAX_STEPS: usize = 1_000_000;
/// Default maximum CEK frame stack depth.
pub const DEFAULT_MAX_FRAMES: usize = 4_096;
/// Maximum structural recursion depth for runtime `Sch_Write`.
pub(crate) const MAX_WRITE_DEPTH: usize = 128;
/// Maximum output byte budget for a single `write_value_*` call (stops DAG blowup).
pub(crate) const MAX_WRITE_BYTES: usize = 1_048_576;
/// Maximum work-stack comparisons for a single standalone `values_equal` call.
pub(crate) const MAX_EQUAL_STEPS: usize = 250_000;
/// Maximum length accepted by `make-string` / `make-vector` / `string-append`.
pub(crate) const MAX_CONTAINER_LEN: usize = 1_048_576;

/// Opaque index into [`ScriptVm`]'s pair arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PairId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s vector arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VecId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s mutable string arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StrId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s symbol table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s lexical environment arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EnvId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s closure arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClosureId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s continuation arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s port arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PortId(pub(crate) usize);

/// Opaque index into [`ScriptVm`]'s host-registered native procedure arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostProcId(pub(crate) usize);

/// The 9 retail special forms bound in `scheme-report-environment` (`evaluator.cpp:2452-2460`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SpecialForm {
    Lambda,
    Begin,
    Define,
    If,
    Quote,
    Set,
    Eval,
    CallCC,
    Apply,
}

impl SpecialForm {
    /// Retail binding name in `scheme-report-environment`.
    #[must_use]
    pub const fn binding_name(self) -> &'static str {
        match self {
            Self::Lambda => "lambda",
            Self::Begin => "begin",
            Self::Define => "define",
            Self::If => "if",
            Self::Quote => "quote",
            Self::Set => "set!",
            Self::Eval => "eval",
            Self::CallCC => "call-with-current-continuation",
            Self::Apply => "apply",
        }
    }

    /// All 9 retail special forms in registration order.
    pub const ALL: [Self; 9] = [
        Self::Lambda,
        Self::Begin,
        Self::Define,
        Self::If,
        Self::Quote,
        Self::Set,
        Self::Eval,
        Self::CallCC,
        Self::Apply,
    ];
}

/// Compact `Copy` handle representing any runtime Scheme value inside [`ScriptVm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    Nil,
    Bool(bool),
    Char(char),
    Eof,
    Number(ScriptNumber),
    String(StrId),
    Symbol(SymId),
    Pair(PairId),
    Vector(VecId),
    Closure(ClosureId),
    Native(NativeId),
    HostNative(HostProcId),
    SpecialForm(SpecialForm),
    Continuation(ContId),
    Env(EnvId),
    Port(PortId),
    Unspecified,
}

/// Lexical scope storing ASCII-lowercased keys in a deterministic `BTreeMap`.
#[derive(Debug, Clone)]
pub(crate) struct Env {
    pub(crate) bindings: BTreeMap<String, Value>,
    pub(crate) parent: Option<EnvId>,
}

impl Env {
    fn new(parent: Option<EnvId>) -> Self {
        Self {
            bindings: BTreeMap::new(),
            parent,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Closure {
    pub(crate) params: Value,
    pub(crate) body: Value,
    pub(crate) env: EnvId,
}

#[derive(Debug, Clone)]
pub(crate) struct HostProc {
    pub(crate) id: u32,
    pub(crate) name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PortKind {
    StdIn,
    StdOut,
    StdErr,
    HostInput(u32),
    HostOutput(u32),
}

/// Bitmask flags matching retail `ScriptPort::modeMask` (`1 = input`, `2 = output`).
pub(crate) const PORT_MODE_INPUT: u8 = 1;
pub(crate) const PORT_MODE_OUTPUT: u8 = 2;

#[derive(Debug, Clone)]
pub(crate) struct PortEntry {
    pub(crate) kind: PortKind,
    pub(crate) mode_mask: u8,
    pub(crate) closed: bool,
    pub(crate) unread: VecDeque<u8>,
}

#[derive(Debug, Clone)]
struct Frame {
    expr: Value,
    values: Vec<Value>,
    state: u32,
    env: EnvId,
}

/// Formatting options matching `ScriptWriteCtx::options` (`*options & 1` dumps closure internals).
#[derive(Debug, Clone, Copy, Default)]
pub struct WriteOptions {
    pub dump_closures: bool,
}

/// Pure-Rust iterative CEK Scheme virtual machine.
pub struct ScriptVm {
    pub(crate) pairs: Vec<(Value, Value)>,
    pub(crate) vectors: Vec<Vec<Value>>,
    pub(crate) strings: Vec<String>,
    pub(crate) symbols: Vec<String>,
    pub(crate) envs: Vec<Env>,
    pub(crate) closures: Vec<Closure>,
    continuations: Vec<Vec<Frame>>,
    pub(crate) ports: Vec<PortEntry>,
    pub(crate) host_procs: Vec<HostProc>,
    pub(crate) report_env: EnvId,
    pub(crate) interaction_env: EnvId,
    pub(crate) stdin_port: PortId,
    pub(crate) stdout_port: PortId,
    pub(crate) stderr_port: PortId,
    frames: Vec<Frame>,
    pub(crate) aborted: bool,
    pub(crate) exception_values: Vec<Value>,
    steps: usize,
    max_steps: usize,
    max_frames: usize,
}

impl Default for ScriptVm {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptVm {
    /// Creates a new Scheme VM with default `home-directory` `".\\"`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_home_dir(".\\")
    }

    /// Creates a new Scheme VM with `home-directory` bound to `home_dir`.
    ///
    /// Matches retail `Sch_Construct` (`evaluator.cpp:2403-2488`): populates
    /// `scheme-report-environment` with the 9 special forms, all 107 built-in natives,
    /// and `home-directory`, then clones it into `interaction-environment` (`SchScope_Copy`).
    #[must_use]
    pub fn with_home_dir(home_dir: &str) -> Self {
        let mut vm = Self {
            pairs: Vec::new(),
            vectors: Vec::new(),
            strings: Vec::new(),
            symbols: Vec::new(),
            envs: Vec::new(),
            closures: Vec::new(),
            continuations: Vec::new(),
            ports: Vec::new(),
            host_procs: Vec::new(),
            report_env: EnvId(0),
            interaction_env: EnvId(0),
            stdin_port: PortId(0),
            stdout_port: PortId(1),
            stderr_port: PortId(2),
            frames: Vec::new(),
            aborted: false,
            exception_values: Vec::new(),
            steps: 0,
            max_steps: DEFAULT_MAX_STEPS,
            max_frames: DEFAULT_MAX_FRAMES,
        };

        vm.stdin_port = vm.alloc_port(PortKind::StdIn, PORT_MODE_INPUT);
        vm.stdout_port = vm.alloc_port(PortKind::StdOut, PORT_MODE_OUTPUT);
        vm.stderr_port = vm.alloc_port(PortKind::StdErr, PORT_MODE_OUTPUT);

        let report_env = vm.alloc_env(None);
        vm.report_env = report_env;

        for sf in SpecialForm::ALL {
            vm.env_define(report_env, sf.binding_name(), Value::SpecialForm(sf));
        }
        register_builtin_natives(&mut vm, report_env);

        let home_str = vm.alloc_string(home_dir);
        vm.env_define(report_env, "home-directory", Value::String(home_str));

        vm.interaction_env = vm.clone_env(report_env);
        vm
    }

    /// Sets the maximum VM step / allocation-unit budget per top-level evaluation.
    pub fn set_max_steps(&mut self, max_steps: usize) {
        self.max_steps = max_steps;
    }

    /// Sets the maximum CEK frame stack depth.
    pub fn set_max_frames(&mut self, max_frames: usize) {
        self.max_frames = max_frames;
    }

    /// Returns `true` if the last evaluation aborted (via diagnostic, `exception`, or limit).
    #[must_use]
    pub const fn aborted(&self) -> bool {
        self.aborted
    }

    /// Returns the arguments captured by the last `(exception ...)` call (`vecVals`).
    #[must_use]
    pub fn exception_values(&self) -> &[Value] {
        &self.exception_values
    }

    /// Returns the `scheme-report-environment` handle.
    #[must_use]
    pub const fn report_env(&self) -> EnvId {
        self.report_env
    }

    /// Returns the `interaction-environment` handle.
    #[must_use]
    pub const fn interaction_env(&self) -> EnvId {
        self.interaction_env
    }

    /// Returns sorted binding keys in `env` (deterministic `BTreeMap` order).
    #[must_use]
    pub fn env_binding_names(&self, env: EnvId) -> Vec<String> {
        self.envs[env.0].bindings.keys().cloned().collect()
    }

    /// Registers an extensible Stage 4 host native in both `report_env` and `interaction_env`.
    pub fn register_host_native(&mut self, name: &str, proc_id: u32) -> HostProcId {
        let id = HostProcId(self.host_procs.len());
        self.host_procs.push(HostProc {
            id: proc_id,
            name: name.to_string(),
        });
        let val = Value::HostNative(id);
        self.env_define(self.report_env, name, val);
        self.env_define(self.interaction_env, name, val);
        id
    }

    // -----------------------------------------------------------------------
    // Arena allocators & typed accessors

    pub fn alloc_pair(&mut self, car: Value, cdr: Value) -> PairId {
        let id = PairId(self.pairs.len());
        self.pairs.push((car, cdr));
        id
    }

    pub fn alloc_vector(&mut self, elems: Vec<Value>) -> VecId {
        let id = VecId(self.vectors.len());
        self.vectors.push(elems);
        id
    }

    pub fn alloc_string(&mut self, text: impl Into<String>) -> StrId {
        let id = StrId(self.strings.len());
        self.strings.push(text.into());
        id
    }

    pub fn alloc_symbol(&mut self, name: impl Into<String>) -> SymId {
        let id = SymId(self.symbols.len());
        self.symbols.push(name.into());
        id
    }

    pub(crate) fn alloc_env(&mut self, parent: Option<EnvId>) -> EnvId {
        let id = EnvId(self.envs.len());
        self.envs.push(Env::new(parent));
        id
    }

    pub(crate) fn clone_env(&mut self, src: EnvId) -> EnvId {
        let cloned = self.envs[src.0].clone();
        let id = EnvId(self.envs.len());
        self.envs.push(cloned);
        id
    }

    pub(crate) fn alloc_closure(&mut self, params: Value, body: Value, env: EnvId) -> ClosureId {
        let id = ClosureId(self.closures.len());
        self.closures.push(Closure { params, body, env });
        id
    }

    pub(crate) fn alloc_port(&mut self, kind: PortKind, mode_mask: u8) -> PortId {
        let id = PortId(self.ports.len());
        self.ports.push(PortEntry {
            kind,
            mode_mask,
            closed: false,
            unread: VecDeque::new(),
        });
        id
    }

    /// Reads `(car, cdr)` of a pair.
    #[must_use]
    pub fn pair(&self, id: PairId) -> (Value, Value) {
        self.pairs[id.0]
    }

    /// Reads the UTF-8 contents of a Scheme string.
    #[must_use]
    pub fn string(&self, id: StrId) -> &str {
        &self.strings[id.0]
    }

    /// Reads the UTF-8 name of a Scheme symbol.
    #[must_use]
    pub fn symbol(&self, id: SymId) -> &str {
        &self.symbols[id.0]
    }

    /// Reads the elements of a Scheme vector.
    #[must_use]
    pub fn vector(&self, id: VecId) -> &[Value] {
        &self.vectors[id.0]
    }

    /// Constructs a proper Scheme list from `elems`.
    pub fn make_list(&mut self, elems: &[Value]) -> Value {
        let mut acc = Value::Nil;
        for &elem in elems.iter().rev() {
            let pid = self.alloc_pair(elem, acc);
            acc = Value::Pair(pid);
        }
        acc
    }

    /// Converts an immutable AST [`Datum`] into an arena-resident VM [`Value`] iteratively.
    pub fn datum_to_value(&mut self, datum: &Datum) -> Value {
        enum Work<'a> {
            Visit(&'a Datum),
            BuildPair,
            BuildVector(usize),
        }

        let mut work = vec![Work::Visit(datum)];
        let mut results: Vec<Value> = Vec::new();

        while let Some(step) = work.pop() {
            match step {
                Work::Visit(d) => match d {
                    Datum::Nil => results.push(Value::Nil),
                    Datum::Bool(b) => results.push(Value::Bool(*b)),
                    Datum::Char(ch) => results.push(Value::Char(*ch)),
                    Datum::Eof => results.push(Value::Eof),
                    Datum::Number(n) => results.push(Value::Number(*n)),
                    Datum::String(s) => {
                        let id = self.alloc_string(s.as_str());
                        results.push(Value::String(id));
                    }
                    Datum::Symbol(s) => {
                        let id = self.alloc_symbol(s.as_str());
                        results.push(Value::Symbol(id));
                    }
                    Datum::Unspecified => results.push(Value::Unspecified),
                    Datum::Pair(pair) => {
                        work.push(Work::BuildPair);
                        work.push(Work::Visit(&pair.1));
                        work.push(Work::Visit(&pair.0));
                    }
                    Datum::Vector(elems) => {
                        work.push(Work::BuildVector(elems.len()));
                        for elem in elems.iter().rev() {
                            work.push(Work::Visit(elem));
                        }
                    }
                },
                Work::BuildPair => {
                    let cdr = results.pop().unwrap_or(Value::Nil);
                    let car = results.pop().unwrap_or(Value::Nil);
                    let pid = self.alloc_pair(car, cdr);
                    results.push(Value::Pair(pid));
                }
                Work::BuildVector(len) => {
                    let start = results.len().saturating_sub(len);
                    let elems = results.split_off(start);
                    let vid = self.alloc_vector(elems);
                    results.push(Value::Vector(vid));
                }
            }
        }

        results.pop().unwrap_or(Value::Nil)
    }

    /// Returns the retail type name string (`GetTypeName`) for `val`.
    #[must_use]
    pub fn type_name(&self, val: Value) -> &'static str {
        match val {
            Value::Nil | Value::Bool(_) | Value::Char(_) | Value::Eof => "<IMMEDIATE>",
            Value::Number(_) => "Number",
            Value::String(_) => "String",
            Value::Symbol(_) => "Identifier",
            Value::Pair(_) => "Pair",
            Value::Vector(_) => "Vector",
            Value::Closure(_) | Value::Native(_) | Value::HostNative(_) => "Closure",
            Value::SpecialForm(_) => "SpecialForm",
            Value::Continuation(_) => "Continuation",
            Value::Env(_) => "Environment",
            Value::Port(_) => "Port",
            Value::Unspecified => "Unspecified",
        }
    }

    // -----------------------------------------------------------------------
    // Deterministic BTreeMap lexical environment operations

    /// Defines or overwrites `name` (ASCII case-insensitively) in `env`.
    pub fn env_define(&mut self, env: EnvId, name: &str, val: Value) {
        self.envs[env.0]
            .bindings
            .insert(name.to_ascii_lowercase(), val);
    }

    /// Looks up `name` (ASCII case-insensitively) walking `env` and its parents.
    #[must_use]
    pub fn env_lookup(&self, env: EnvId, name: &str) -> Option<Value> {
        let key = name.to_ascii_lowercase();
        let mut cur = Some(env);
        while let Some(eid) = cur {
            let scope = &self.envs[eid.0];
            if let Some(&val) = scope.bindings.get(&key) {
                return Some(val);
            }
            cur = scope.parent;
        }
        None
    }

    /// Updates the nearest lexical scope defining `name`; returns `true` if found.
    pub fn env_set(&mut self, env: EnvId, name: &str, val: Value) -> bool {
        let key = name.to_ascii_lowercase();
        let mut cur = Some(env);
        while let Some(eid) = cur {
            if let Some(slot) = self.envs[eid.0].bindings.get_mut(&key) {
                *slot = val;
                return true;
            }
            cur = self.envs[eid.0].parent;
        }
        false
    }

    // -----------------------------------------------------------------------
    // Top-level evaluation entry points

    /// Evaluates one top-level [`Datum`] matching retail `Sch_EvalTop` (`evaluator.cpp:2931`),
    /// passing it through `internal-macro-expand` in `interaction-environment`.
    pub fn eval_datum(&mut self, datum: &Datum, host: &mut dyn ScriptHost) -> Value {
        let val = self.datum_to_value(datum);
        self.eval_top_value(val, host)
    }

    /// Evaluates an already-allocated [`Value`] at the top level via `internal-macro-expand`.
    pub fn eval_top_value(&mut self, expr: Value, host: &mut dyn ScriptHost) -> Value {
        self.aborted = false;
        self.exception_values.clear();
        self.frames.clear();
        self.steps = 0;

        let macro_fn = self
            .env_lookup(self.interaction_env, "internal-macro-expand")
            .unwrap_or(Value::Nil);

        // Phase 1: run `(internal-macro-expand '<expr>)`.
        self.frames.push(Frame {
            expr: Value::Nil,
            values: Vec::new(),
            state: 0,
            env: self.interaction_env,
        });
        self.frames.push(Frame {
            expr: Value::Nil,
            values: vec![macro_fn, expr],
            state: 0,
            env: self.interaction_env,
        });
        self.run(host);

        if self.aborted {
            self.frames.clear();
            return Value::Unspecified;
        }

        let expanded = self
            .frames
            .first()
            .and_then(|f| f.values.first().copied())
            .unwrap_or(Value::Unspecified);

        // Phase 2: evaluate expanded form in `interaction_env`.
        self.frames.clear();
        self.frames.push(Frame {
            expr: Value::Nil,
            values: Vec::new(),
            state: 0,
            env: self.interaction_env,
        });
        self.frames.push(Frame {
            expr: expanded,
            values: Vec::new(),
            state: 0,
            env: self.interaction_env,
        });
        self.run(host);

        let result = if self.aborted {
            Value::Unspecified
        } else {
            self.frames
                .first()
                .and_then(|f| f.values.first().copied())
                .unwrap_or(Value::Unspecified)
        };
        self.frames.clear();
        result
    }

    /// Parses all top-level expressions from plain or `"SDTE"`-encrypted CP1251 bytes and
    /// evaluates each sequentially, returning the last value (`None` for empty/comment-only input).
    pub fn eval_bytes(&mut self, bytes: &[u8], host: &mut dyn ScriptHost) -> Option<Value> {
        self.aborted = false;
        self.exception_values.clear();
        let mut reader = ScriptReader::new(SdteSource::new(SliceSource::new(bytes)));
        let (datums, diags) = reader.read_all();
        for diag in &diags {
            host.on_diagnostic(&VmDiagnostic::from_script_diagnostic(diag));
        }
        let mut last = None;
        for datum in &datums {
            let val = self.eval_datum(datum, host);
            last = Some(val);
            if self.aborted {
                break;
            }
        }
        last
    }

    /// Encodes a UTF-8 Scheme snippet to CP1251 and evaluates all expressions via [`Self::eval_bytes`].
    pub fn eval_str(&mut self, source: &str, host: &mut dyn ScriptHost) -> Option<Value> {
        let cp1251 = encode_cp1251(source);
        self.eval_bytes(&cp1251, host)
    }

    // -----------------------------------------------------------------------
    // Diagnostic / step-budget helpers

    pub(crate) fn charge_steps(&mut self, cost: usize, host: &mut dyn ScriptHost) -> bool {
        self.steps = self.steps.saturating_add(cost);
        if self.steps > self.max_steps {
            let msg = format!("VM step limit exceeded ({})", self.max_steps);
            self.emit_limit_abort(msg, host);
            return false;
        }
        true
    }

    fn emit_limit_abort(&mut self, message: String, host: &mut dyn ScriptHost) {
        self.aborted = true;
        host.on_diagnostic(&VmDiagnostic {
            kind: VmDiagnosticKind::RuntimeLimit,
            code: 1,
            severity: 256,
            message,
        });
    }

    pub(crate) fn emit_error(
        &mut self,
        code: i32,
        severity: i32,
        arg1: &str,
        arg2: &str,
        host: &mut dyn ScriptHost,
    ) {
        let tmpl = format_error_text(code, severity)
            .unwrap_or_else(|| format!("**** ? [{code:03}] Unknown error"));
        let message = format_retail_template(&tmpl, &[arg1, arg2]);
        host.on_diagnostic(&VmDiagnostic {
            kind: VmDiagnosticKind::Error,
            code,
            severity,
            message,
        });
        if severity != 0 && severity <= 1 {
            self.aborted = true;
        }
    }

    pub(crate) fn emit_message(&mut self, code: i32, args: &[&str], host: &mut dyn ScriptHost) {
        let tmpl = format_message_text(code)
            .unwrap_or_else(|| format!("**** [{code:03}] Unknown message"));
        let message = format_retail_template(&tmpl, args);
        let cp1251_msg = encode_cp1251(&message);
        host.stderr_write_bytes(&cp1251_msg);
        let dump = self.format_stack_dump();
        host.stderr_write_bytes(&encode_cp1251(&dump));
        host.stderr_write_bytes(&cp1251_msg);
        self.aborted = true;
        host.on_diagnostic(&VmDiagnostic {
            kind: VmDiagnosticKind::Message,
            code,
            severity: 256,
            message,
        });
    }

    pub(crate) fn emit_message0(&mut self, code: i32, host: &mut dyn ScriptHost) {
        self.emit_message(code, &[], host);
    }

    pub(crate) fn emit_message1(&mut self, code: i32, arg1: &str, host: &mut dyn ScriptHost) {
        self.emit_message(code, &[arg1], host);
    }

    pub(crate) fn emit_message2(
        &mut self,
        code: i32,
        arg1: &str,
        arg2: &str,
        host: &mut dyn ScriptHost,
    ) {
        self.emit_message(code, &[arg1, arg2], host);
    }

    fn format_stack_dump(&self) -> String {
        let mut out = String::from("\r\nSTACK TRACE:");
        for frame in self.frames.iter().rev() {
            out.push_str("\r\n-------------------------------------------------------------");
            out.push_str("\r\nreturned:");
            for &v in &frame.values {
                out.push_str(&self.write_value_utf8(v));
            }
            out.push_str("\r\nform:\r\n");
            out.push_str(&self.write_value_utf8(frame.expr));
            out.push_str("\r\n\r\n\r\n");
        }
        out
    }

    // -----------------------------------------------------------------------
    // Iterative CEK run loop (`Sch_Run`, `evaluator.cpp:3047`)

    fn run(&mut self, host: &mut dyn ScriptHost) {
        while !self.aborted {
            if !self.charge_steps(1, host) {
                self.frames.clear();
                return;
            }
            if self.frames.is_empty() {
                self.emit_error(12, 1, "", "", host);
                return;
            }
            if self.frames.len() > self.max_frames {
                let msg = format!("VM frame depth exceeded ({})", self.max_frames);
                self.emit_limit_abort(msg, host);
                self.frames.clear();
                return;
            }

            let frame_count = self.frames.len();
            let top = &self.frames[frame_count - 1];
            let expr = top.expr;
            let first_val = top.values.first().copied();
            let values_empty = top.values.is_empty();
            let env = top.env;

            if expr == Value::Nil && frame_count < 2 {
                return;
            }

            if let Some(Value::SpecialForm(sf)) = first_val {
                self.step_special_form(sf, host);
                continue;
            }

            if expr == Value::Nil {
                if values_empty {
                    self.pop_return(Value::Nil, host);
                    continue;
                }
                let head = first_val.unwrap_or(Value::Nil);
                match head {
                    Value::Nil => self.emit_message0(31, host),
                    Value::Closure(cid) => self.apply_closure(cid, host),
                    Value::Native(nid) => self.apply_builtin_native(nid, host),
                    Value::HostNative(hid) => self.apply_host_native(hid, host),
                    Value::Continuation(kid) => self.resume_continuation(kid, host),
                    other => self.emit_message1(29, self.type_name(other), host),
                }
                continue;
            }

            if matches!(expr, Value::Pair(_)) {
                self.eval_next(0, host);
                continue;
            }

            // Improper call tail `(f 1 . 2)` when `values` is already non-empty.
            if !values_empty {
                self.emit_message1(17, "eval", host);
                continue;
            }

            let resolved = match expr {
                Value::Symbol(sid) => {
                    if let Some(found) = self.env_lookup(env, &self.symbols[sid.0]) {
                        found
                    } else {
                        let sym_name = self.symbols[sid.0].clone();
                        self.emit_message1(32, &sym_name, host);
                        Value::Nil
                    }
                }
                other => other,
            };
            self.pop_return(resolved, host);
        }
        self.frames.clear();
    }

    fn append_to_top(&mut self, val: Value, host: &mut dyn ScriptHost) {
        let frame_count = self.frames.len();
        if let Some(top) = self.frames.last_mut() {
            let was_empty = top.values.is_empty();
            top.values.push(val);
            if was_empty && val == Value::Nil && frame_count > 1 && !self.aborted {
                self.emit_message0(31, host);
            }
        }
    }

    fn pop_return(&mut self, val: Value, host: &mut dyn ScriptHost) {
        self.frames.pop();
        self.append_to_top(val, host);
    }

    fn push_child_frame(&mut self, expr: Value, env: EnvId) {
        self.frames.push(Frame {
            expr,
            values: Vec::new(),
            state: 0,
            env,
        });
    }

    /// Evaluates `car(top.expr)` and advances `top.expr = cdr(top.expr)` with `top.state = next_state`.
    fn eval_next(&mut self, next_state: u32, host: &mut dyn ScriptHost) {
        let (expr, env) = {
            let top = self.frames.last().expect("frame stack non-empty");
            (top.expr, top.env)
        };
        let Value::Pair(pid) = expr else {
            self.emit_message1(17, "eval", host);
            return;
        };
        let (car, cdr) = self.pairs[pid.0];

        match car {
            Value::Pair(_) => {
                let top = self.frames.last_mut().expect("frame stack non-empty");
                top.expr = cdr;
                top.state = next_state;
                self.push_child_frame(car, env);
            }
            Value::Symbol(sid) => {
                let resolved = if let Some(found) = self.env_lookup(env, &self.symbols[sid.0]) {
                    found
                } else {
                    let sym_name = self.symbols[sid.0].clone();
                    self.emit_message1(32, &sym_name, host);
                    Value::Nil
                };
                self.append_to_top(resolved, host);
                if let Some(top) = self.frames.last_mut() {
                    top.expr = cdr;
                    top.state = next_state;
                }
            }
            other => {
                self.append_to_top(other, host);
                if let Some(top) = self.frames.last_mut() {
                    top.expr = cdr;
                    top.state = next_state;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 9 Special Forms

    fn step_special_form(&mut self, sf: SpecialForm, host: &mut dyn ScriptHost) {
        match sf {
            SpecialForm::Lambda => self.step_lambda(host),
            SpecialForm::Begin => self.step_begin(host),
            SpecialForm::Define => self.step_define(host),
            SpecialForm::If => self.step_if(host),
            SpecialForm::Quote => self.step_quote(host),
            SpecialForm::Set => self.step_set(host),
            SpecialForm::Eval => self.step_eval(host),
            SpecialForm::CallCC => self.step_callcc(host),
            SpecialForm::Apply => self.step_apply(host),
        }
    }

    fn step_lambda(&mut self, host: &mut dyn ScriptHost) {
        let (expr, state, env) = {
            let top = self.frames.last().expect("frame stack non-empty");
            (top.expr, top.state, top.env)
        };
        if state != 0 {
            return;
        }
        let Value::Pair(pid) = expr else {
            self.emit_message1(30, "lambda", host);
            return;
        };
        let (params, body) = self.pairs[pid.0];
        if !matches!(body, Value::Pair(_)) {
            self.emit_message1(30, "lambda", host);
            return;
        }
        let cid = self.alloc_closure(params, body, env);
        self.pop_return(Value::Closure(cid), host);
    }

    fn step_begin(&mut self, host: &mut dyn ScriptHost) {
        let expr = self.frames.last().expect("frame stack non-empty").expr;
        if expr == Value::Nil {
            self.pop_return(Value::Nil, host);
            return;
        }
        let Value::Pair(pid) = expr else {
            self.emit_message1(17, "begin", host);
            return;
        };
        let (car, cdr) = self.pairs[pid.0];
        if cdr == Value::Nil {
            // Tail-evaluate the final expression in the current frame.
            let top = self.frames.last_mut().expect("frame stack non-empty");
            top.expr = car;
            top.values.clear();
            top.state = 0;
        } else if matches!(cdr, Value::Pair(_)) {
            if let Some(top) = self.frames.last_mut()
                && top.values.len() > 1
            {
                top.values.truncate(1);
            }
            self.eval_next(0, host);
        } else {
            self.emit_message1(17, "begin", host);
        }
    }

    fn step_define(&mut self, host: &mut dyn ScriptHost) {
        let (expr, state, env) = {
            let top = self.frames.last().expect("frame stack non-empty");
            (top.expr, top.state, top.env)
        };
        if state == 0 {
            let Value::Pair(pid) = expr else {
                self.emit_message1(30, "define", host);
                return;
            };
            let (head, rest) = self.pairs[pid.0];
            match head {
                Value::Pair(head_pid) => {
                    let (fn_name, params) = self.pairs[head_pid.0];
                    let Value::Symbol(sym_id) = fn_name else {
                        self.emit_message1(10, "define", host);
                        return;
                    };
                    if !matches!(rest, Value::Pair(_)) {
                        self.emit_message1(30, "define", host);
                        return;
                    }
                    let cid = self.alloc_closure(params, rest, env);
                    let name = self.symbols[sym_id.0].clone();
                    self.env_define(env, &name, Value::Closure(cid));
                    self.pop_return(Value::Unspecified, host);
                }
                Value::Symbol(_) => {
                    let Value::Pair(rest_pid) = rest else {
                        self.emit_message1(30, "define", host);
                        return;
                    };
                    let (val_expr, _) = self.pairs[rest_pid.0];
                    let top = self.frames.last_mut().expect("frame stack non-empty");
                    top.values.push(head);
                    top.expr = rest;
                    top.state = 1;
                    self.push_child_frame(val_expr, env);
                }
                _ => {
                    self.emit_message1(10, "define", host);
                }
            }
        } else if state == 1 {
            let (sym_val, val) = {
                let top = self.frames.last().expect("frame stack non-empty");
                if top.values.len() < 3 {
                    self.emit_message1(30, "define", host);
                    return;
                }
                (top.values[1], top.values[2])
            };
            let Value::Symbol(sym_id) = sym_val else {
                self.emit_message1(10, "define", host);
                return;
            };
            let name = self.symbols[sym_id.0].clone();
            self.env_define(env, &name, val);
            self.pop_return(Value::Unspecified, host);
        }
    }

    fn step_set(&mut self, host: &mut dyn ScriptHost) {
        let (expr, state, env) = {
            let top = self.frames.last().expect("frame stack non-empty");
            (top.expr, top.state, top.env)
        };
        if state == 0 {
            let Value::Pair(pid) = expr else {
                self.emit_message1(30, "set!", host);
                return;
            };
            let (sym_val, rest) = self.pairs[pid.0];
            if !matches!(sym_val, Value::Symbol(_)) {
                self.emit_message1(10, "set!", host);
                return;
            }
            let Value::Pair(rest_pid) = rest else {
                self.emit_message1(30, "set!", host);
                return;
            };
            let (val_expr, _) = self.pairs[rest_pid.0];
            let top = self.frames.last_mut().expect("frame stack non-empty");
            top.values.push(sym_val);
            top.expr = rest;
            top.state = 1;
            self.push_child_frame(val_expr, env);
        } else if state == 1 {
            let (sym_val, val) = {
                let top = self.frames.last().expect("frame stack non-empty");
                if top.values.len() < 3 {
                    self.emit_message1(30, "set!", host);
                    return;
                }
                (top.values[1], top.values[2])
            };
            let Value::Symbol(sym_id) = sym_val else {
                self.emit_message1(10, "set!", host);
                return;
            };
            let name = self.symbols[sym_id.0].clone();
            if !self.env_set(env, &name, val) {
                self.emit_message1(32, &name, host);
            }
            self.pop_return(Value::Unspecified, host);
        }
    }

    fn step_if(&mut self, host: &mut dyn ScriptHost) {
        let (expr, state) = {
            let top = self.frames.last().expect("frame stack non-empty");
            (top.expr, top.state)
        };
        if state == 0 {
            if !matches!(expr, Value::Pair(_)) {
                self.emit_message1(30, "if", host);
                return;
            }
            self.eval_next(1, host);
            return;
        }
        if state != 1 {
            return;
        }
        let cond_val = self
            .frames
            .last()
            .and_then(|f| f.values.get(1).copied())
            .unwrap_or(Value::Nil);
        let truth = !matches!(cond_val, Value::Bool(false));
        let Value::Pair(pid) = expr else {
            self.pop_return(Value::Unspecified, host);
            return;
        };
        let (then_expr, after_then) = self.pairs[pid.0];
        if truth {
            let top = self.frames.last_mut().expect("frame stack non-empty");
            top.expr = then_expr;
            top.values.clear();
            top.state = 0;
        } else if let Value::Pair(else_pid) = after_then {
            let (else_expr, _) = self.pairs[else_pid.0];
            let top = self.frames.last_mut().expect("frame stack non-empty");
            top.expr = else_expr;
            top.values.clear();
            top.state = 0;
        } else {
            self.pop_return(Value::Unspecified, host);
        }
    }

    fn step_quote(&mut self, host: &mut dyn ScriptHost) {
        let expr = self.frames.last().expect("frame stack non-empty").expr;
        let Value::Pair(pid) = expr else {
            self.emit_message1(30, "quote", host);
            return;
        };
        let (datum, _) = self.pairs[pid.0];
        self.pop_return(datum, host);
    }

    fn step_eval(&mut self, host: &mut dyn ScriptHost) {
        let (expr, state) = {
            let top = self.frames.last().expect("frame stack non-empty");
            (top.expr, top.state)
        };
        if state == 0 {
            if !matches!(expr, Value::Pair(_)) {
                self.emit_message1(30, "eval", host);
                return;
            }
            self.eval_next(1, host);
            return;
        }
        if state == 1 {
            if !matches!(expr, Value::Pair(_)) {
                self.emit_message1(30, "eval", host);
                return;
            }
            self.eval_next(2, host);
            return;
        }
        let (target_expr, target_env) = {
            let top = self.frames.last().expect("frame stack non-empty");
            if top.values.len() < 3 {
                self.emit_message1(30, "eval", host);
                return;
            }
            (top.values[1], top.values[2])
        };
        let Value::Env(eid) = target_env else {
            self.emit_error(2, 1, self.type_name(target_env), "Environment", host);
            return;
        };
        let top = self.frames.last_mut().expect("frame stack non-empty");
        top.expr = target_expr;
        top.values.clear();
        top.state = 0;
        top.env = eid;
    }

    fn step_callcc(&mut self, host: &mut dyn ScriptHost) {
        let (expr, state) = {
            let top = self.frames.last().expect("frame stack non-empty");
            (top.expr, top.state)
        };
        if state == 0 {
            if !matches!(expr, Value::Pair(_)) {
                self.emit_message1(30, "call-with-current-continuation", host);
                return;
            }
            self.eval_next(1, host);
            return;
        }
        if state != 1 {
            return;
        }
        let proc_val = self
            .frames
            .last()
            .and_then(|f| f.values.get(1).copied())
            .unwrap_or(Value::Nil);

        let saved_len = self.frames.len().saturating_sub(1);
        let saved = self.frames[..saved_len].to_vec();
        let kid = ContId(self.continuations.len());
        self.continuations.push(saved);

        let top = self.frames.last_mut().expect("frame stack non-empty");
        top.expr = Value::Nil;
        top.values.clear();
        top.values.push(proc_val);
        top.values.push(Value::Continuation(kid));
        top.state = 0;
    }

    fn step_apply(&mut self, host: &mut dyn ScriptHost) {
        let expr = self.frames.last().expect("frame stack non-empty").expr;
        if expr != Value::Nil {
            if matches!(expr, Value::Pair(_)) {
                self.eval_next(0, host);
            } else {
                self.emit_message0(25, host);
            }
            return;
        }

        let (mut vals, list_arg) = {
            let top = self.frames.last_mut().expect("frame stack non-empty");
            if top.values.len() < 3 {
                self.emit_message1(33, "apply", host);
                return;
            }
            let list_arg = top.values.pop().expect("len >= 3");
            top.values.remove(0); // drop SpecialForm(Apply)
            (std::mem::take(&mut top.values), list_arg)
        };

        let mut cur = list_arg;
        while cur != Value::Nil {
            if !self.charge_steps(1, host) {
                return;
            }
            if let Value::Pair(pid) = cur {
                let (car, cdr) = self.pairs[pid.0];
                vals.push(car);
                cur = cdr;
            } else {
                if let Some(top) = self.frames.last_mut() {
                    top.values = vals;
                    top.state = 0;
                }
                self.emit_message0(25, host);
                return;
            }
        }
        if let Some(top) = self.frames.last_mut() {
            top.values = vals;
            top.state = 0;
        }
    }

    // -----------------------------------------------------------------------
    // Procedure application (`Closure_Apply`, `Native_Apply`, `Continuation_Resume`)

    fn apply_closure(&mut self, cid: ClosureId, host: &mut dyn ScriptHost) {
        let closure = self.closures[cid.0];
        let args: Vec<Value> = self
            .frames
            .last()
            .map(|f| f.values[1..].to_vec())
            .unwrap_or_default();

        let call_env = self.alloc_env(Some(closure.env));
        let mut arg_idx = 0usize;
        let mut cur_param = closure.params;

        while cur_param != Value::Nil {
            if !self.charge_steps(1, host) {
                return;
            }
            match cur_param {
                Value::Pair(pid) => {
                    if arg_idx >= args.len() {
                        break;
                    }
                    let (car, cdr) = self.pairs[pid.0];
                    if let Value::Symbol(sym_id) = car {
                        let name = self.symbols[sym_id.0].clone();
                        self.env_define(call_env, &name, args[arg_idx]);
                    } else {
                        self.emit_message0(26, host);
                        return;
                    }
                    arg_idx += 1;
                    cur_param = cdr;
                }
                Value::Symbol(sym_id) => {
                    let rest_list = self.make_list(&args[arg_idx..]);
                    let name = self.symbols[sym_id.0].clone();
                    self.env_define(call_env, &name, rest_list);
                    arg_idx = args.len();
                    cur_param = Value::Nil;
                    break;
                }
                _ => {
                    self.emit_message0(26, host);
                    return;
                }
            }
        }

        if arg_idx >= args.len() {
            if cur_param != Value::Nil {
                self.emit_message0(27, host);
                return;
            }
        } else if cur_param == Value::Nil {
            self.emit_message0(28, host);
            return;
        }

        let top = self.frames.last_mut().expect("frame stack non-empty");
        top.values.clear();
        top.state = 0;
        top.env = call_env;
        match closure.body {
            Value::Pair(pid) => {
                let (first, rest) = self.pairs[pid.0];
                if rest == Value::Nil {
                    top.expr = first;
                } else {
                    top.expr = closure.body;
                    top.values.push(Value::SpecialForm(SpecialForm::Begin));
                }
            }
            other => {
                top.expr = other;
            }
        }
    }

    fn apply_builtin_native(&mut self, nid: NativeId, host: &mut dyn ScriptHost) {
        let args: Vec<Value> = self
            .frames
            .last()
            .map(|f| f.values[1..].to_vec())
            .unwrap_or_default();
        let result = apply_native(self, nid, &args, host);
        self.pop_return(result, host);
    }

    fn apply_host_native(&mut self, hid: HostProcId, host: &mut dyn ScriptHost) {
        let args: Vec<Value> = self
            .frames
            .last()
            .map(|f| f.values[1..].to_vec())
            .unwrap_or_default();
        let proc_info = self.host_procs[hid.0].clone();
        match host.call_host_native(proc_info.id, &proc_info.name, &args, self) {
            Ok(val) => self.pop_return(val, host),
            Err(err_msg) => {
                let full = format!("**** [001] {}: {}", proc_info.name, err_msg);
                self.aborted = true;
                host.on_diagnostic(&VmDiagnostic {
                    kind: VmDiagnosticKind::Message,
                    code: 1,
                    severity: 256,
                    message: full,
                });
            }
        }
    }

    fn resume_continuation(&mut self, kid: ContId, host: &mut dyn ScriptHost) {
        let val = {
            let top = self.frames.last().expect("frame stack non-empty");
            if top.values.len() < 2 {
                self.emit_message1(33, "continuation", host);
                return;
            }
            top.values[1]
        };
        self.frames = self.continuations[kid.0].clone();
        self.append_to_top(val, host);
    }

    // -----------------------------------------------------------------------
    // Unread-buffered Port I/O (`read-char`, `peek-char`, `char-ready?`, `read`, `write`)

    pub(crate) fn port_read_byte_raw(
        &mut self,
        port_id: PortId,
        host: &mut dyn ScriptHost,
    ) -> Option<u8> {
        let entry = &mut self.ports[port_id.0];
        if entry.closed || (entry.mode_mask & PORT_MODE_INPUT) == 0 {
            return None;
        }
        if let Some(b) = entry.unread.pop_front() {
            return Some(b);
        }
        match entry.kind {
            PortKind::StdIn => host.stdin_read_byte(),
            PortKind::HostInput(h) => host.port_read_byte(h),
            PortKind::StdOut | PortKind::StdErr | PortKind::HostOutput(_) => None,
        }
    }

    pub(crate) fn port_peek_byte_raw(
        &mut self,
        port_id: PortId,
        host: &mut dyn ScriptHost,
    ) -> Option<u8> {
        let entry = &mut self.ports[port_id.0];
        if entry.closed || (entry.mode_mask & PORT_MODE_INPUT) == 0 {
            return None;
        }
        if let Some(&b) = entry.unread.front() {
            return Some(b);
        }
        let next = match entry.kind {
            PortKind::StdIn => host.stdin_read_byte(),
            PortKind::HostInput(h) => host.port_read_byte(h),
            PortKind::StdOut | PortKind::StdErr | PortKind::HostOutput(_) => None,
        };
        if let Some(b) = next {
            self.ports[port_id.0].unread.push_back(b);
        }
        next
    }

    pub(crate) fn port_char_ready(&mut self, port_id: PortId, host: &mut dyn ScriptHost) -> bool {
        let entry = &self.ports[port_id.0];
        if entry.closed || (entry.mode_mask & PORT_MODE_INPUT) == 0 {
            return false;
        }
        if !entry.unread.is_empty() {
            return true;
        }
        match entry.kind {
            PortKind::StdIn => host.stdin_char_ready(),
            PortKind::HostInput(h) => host.port_char_ready(h),
            PortKind::StdOut | PortKind::StdErr | PortKind::HostOutput(_) => false,
        }
    }

    pub(crate) fn port_write_bytes(
        &mut self,
        port_id: PortId,
        bytes: &[u8],
        host: &mut dyn ScriptHost,
    ) {
        let entry = &self.ports[port_id.0];
        if entry.closed || (entry.mode_mask & PORT_MODE_OUTPUT) == 0 {
            return;
        }
        match entry.kind {
            PortKind::StdOut => host.stdout_write_bytes(bytes),
            PortKind::StdErr => host.stderr_write_bytes(bytes),
            PortKind::HostOutput(h) => host.port_write_bytes(h, bytes),
            PortKind::StdIn | PortKind::HostInput(_) => {}
        }
    }

    pub(crate) fn port_close(&mut self, port_id: PortId, host: &mut dyn ScriptHost) {
        let entry = &mut self.ports[port_id.0];
        if entry.closed {
            return;
        }
        entry.closed = true;
        entry.unread.clear();
        match entry.kind {
            PortKind::HostInput(h) | PortKind::HostOutput(h) => host.port_close(h),
            PortKind::StdIn | PortKind::StdOut | PortKind::StdErr => {}
        }
    }

    /// Reads one S-expression from an open input port WITHOUT re-wrapping in `SdteSource`
    /// and WITHOUT discarding remaining buffered bytes on the same line.
    pub(crate) fn port_read_datum(&mut self, port_id: PortId, host: &mut dyn ScriptHost) -> Value {
        let (closed, mode_mask, kind) = {
            let entry = &self.ports[port_id.0];
            (entry.closed, entry.mode_mask, entry.kind)
        };
        if closed || (mode_mask & PORT_MODE_INPUT) == 0 {
            return Value::Nil;
        }

        let unread = std::mem::take(&mut self.ports[port_id.0].unread);
        struct PortByteSource<'a> {
            unread: VecDeque<u8>,
            kind: PortKind,
            host: &'a mut dyn ScriptHost,
        }
        impl ByteSource for PortByteSource<'_> {
            fn read_byte(&mut self) -> Option<u8> {
                if let Some(b) = self.unread.pop_front() {
                    return Some(b);
                }
                match self.kind {
                    PortKind::StdIn => self.host.stdin_read_byte(),
                    PortKind::HostInput(h) => self.host.port_read_byte(h),
                    PortKind::StdOut | PortKind::StdErr | PortKind::HostOutput(_) => None,
                }
            }
        }

        let mut diags = Vec::new();
        let (datum, mut remaining_unread, drained) = {
            let mut reader = ScriptReader::new(PortByteSource { unread, kind, host });
            let datum = reader.read_datum_with(&mut |d| diags.push(d));
            let drained = reader.drain_buffered_bytes();
            let remaining_unread = reader.into_source().unread;
            (datum, remaining_unread, drained)
        };

        // Prepend bytes drained from ScriptReader's line buffer before any unconsumed `unread`.
        for b in drained.into_iter().rev() {
            remaining_unread.push_front(b);
        }
        self.ports[port_id.0].unread = remaining_unread;

        for diag in &diags {
            host.on_diagnostic(&VmDiagnostic::from_script_diagnostic(diag));
        }

        match datum {
            Datum::Eof => Value::Nil,
            other => self.datum_to_value(&other),
        }
    }

    // -----------------------------------------------------------------------
    // Equivalence helpers (`eq?`, `eqv?`, `equal?`)

    /// Retail `eq?` (`Nat_EqP`, `natives.cpp:2120`): compares strings by content,
    /// symbols ASCII case-insensitively, numbers via `ScriptNumber::eq_retail`, and
    /// heap containers by arena handle identity.
    #[must_use]
    pub fn values_eq(&self, a: Value, b: Value) -> bool {
        if let (Value::String(x), Value::String(y)) = (a, b) {
            return self.strings[x.0] == self.strings[y.0];
        }
        self.values_eqv(a, b)
    }

    /// Retail `eqv?` (`Nat_Eqv`, `natives.cpp:2327`): identical to `eq?` except strings
    /// compare strictly by identity (`StrId`), not content.
    #[must_use]
    pub fn values_eqv(&self, a: Value, b: Value) -> bool {
        if a == b {
            return true;
        }
        match (a, b) {
            (Value::Symbol(x), Value::Symbol(y)) => {
                ascii_eq_nocase(&self.symbols[x.0], &self.symbols[y.0])
            }
            (Value::Number(x), Value::Number(y)) => x.eq_retail(y),
            _ => false,
        }
    }

    /// Retail `equal?` (`Sch_Equal`, `natives.cpp:2231`) using an iterative work stack
    /// and deterministic `BTreeSet` cycle/DAG memoization so arbitrarily long flat lists,
    /// cyclic structures, and shared DAGs complete safely without stack overflow or hangs.
    #[must_use]
    pub fn values_equal(&self, a: Value, b: Value) -> bool {
        self.values_equal_budgeted(a, b, MAX_EQUAL_STEPS).0
    }

    /// Runs `equal?` with an explicit comparison budget, returning `(is_equal, steps_used)`.
    pub(crate) fn values_equal_budgeted(
        &self,
        a: Value,
        b: Value,
        max_ops: usize,
    ) -> (bool, usize) {
        let mut stack = vec![(a, b)];
        let mut seen_pairs: BTreeSet<(PairId, PairId)> = BTreeSet::new();
        let mut seen_vecs: BTreeSet<(VecId, VecId)> = BTreeSet::new();
        let mut ops = 0usize;

        while let Some((lhs, rhs)) = stack.pop() {
            if lhs == rhs {
                continue;
            }
            ops += 1;
            if ops > max_ops {
                return (false, ops);
            }
            match (lhs, rhs) {
                (Value::Pair(pa), Value::Pair(pb)) => {
                    if !seen_pairs.insert((pa, pb)) {
                        continue;
                    }
                    let (a_car, a_cdr) = self.pairs[pa.0];
                    let (b_car, b_cdr) = self.pairs[pb.0];
                    stack.push((a_cdr, b_cdr));
                    stack.push((a_car, b_car));
                }
                (Value::Vector(va), Value::Vector(vb)) => {
                    if !seen_vecs.insert((va, vb)) {
                        continue;
                    }
                    let ea = &self.vectors[va.0];
                    let eb = &self.vectors[vb.0];
                    if ea.len() != eb.len() {
                        return (false, ops);
                    }
                    for (&x, &y) in ea.iter().zip(eb.iter()).rev() {
                        stack.push((x, y));
                    }
                }
                _ => {
                    if !self.values_eq(lhs, rhs) {
                        return (false, ops);
                    }
                }
            }
        }
        (true, ops)
    }

    // -----------------------------------------------------------------------
    // Runtime `Sch_Write` formatter (`values.cpp:960-1184`)

    /// Formats any runtime [`Value`] into UTF-8 matching retail `Sch_Write` (default options).
    #[must_use]
    pub fn write_value_utf8(&self, val: Value) -> String {
        self.write_value_utf8_with(val, WriteOptions::default())
    }

    /// Formats any runtime [`Value`] into UTF-8 with explicit [`WriteOptions`].
    #[must_use]
    pub fn write_value_utf8_with(&self, val: Value, opts: WriteOptions) -> String {
        let mut out = String::new();
        let mut state = WriteState {
            opts,
            depth: 0,
            active_pairs: BTreeSet::new(),
            active_vecs: BTreeSet::new(),
            truncated: false,
        };
        self.write_value_inner(val, &mut state, 0, &mut out);
        out
    }

    /// Formats any runtime [`Value`] into retail CP1251 bytes via `openkor_formats::cp1251`.
    #[must_use]
    pub fn write_value_cp1251(&self, val: Value) -> Vec<u8> {
        encode_cp1251(&self.write_value_utf8(val))
    }

    fn write_value_inner(&self, val: Value, state: &mut WriteState, rec: usize, out: &mut String) {
        if state.truncated {
            return;
        }
        if out.len() >= MAX_WRITE_BYTES {
            out.push_str(" ... ");
            state.truncated = true;
            return;
        }
        if rec >= MAX_WRITE_DEPTH {
            out.push_str(" ... ");
            return;
        }
        match val {
            Value::Nil | Value::Eof => out.push_str("()"),
            Value::Pair(pid) => {
                if !state.active_pairs.insert(pid) {
                    out.push_str(" ... ");
                    return;
                }
                state.depth += 1;
                write_caret_line(state.depth, out);
                out.push('(');
                let mut trail = vec![pid];
                let (car, mut cur) = self.pairs[pid.0];
                self.write_value_inner(car, state, rec + 1, out);
                loop {
                    if state.truncated || out.len() >= MAX_WRITE_BYTES {
                        if !state.truncated {
                            out.push_str(" ... )");
                            state.truncated = true;
                        }
                        break;
                    }
                    match cur {
                        Value::Nil | Value::Eof => {
                            out.push(')');
                            break;
                        }
                        Value::Pair(next_pid) => {
                            if !state.active_pairs.insert(next_pid) {
                                out.push_str(" . ... )");
                                break;
                            }
                            trail.push(next_pid);
                            let (next_car, next_cdr) = self.pairs[next_pid.0];
                            self.write_value_inner(next_car, state, rec + 1, out);
                            cur = next_cdr;
                        }
                        other => {
                            out.push_str(" . ");
                            self.write_value_inner(other, state, rec + 1, out);
                            out.push(')');
                            break;
                        }
                    }
                }
                for seen in trail {
                    state.active_pairs.remove(&seen);
                }
                state.depth -= 1;
            }
            Value::String(sid) => write_escaped_string(&self.strings[sid.0], out),
            Value::Closure(cid) => {
                out.push_str("#<closure ");
                if state.opts.dump_closures {
                    let clo = self.closures[cid.0];
                    self.write_value_inner(clo.params, state, rec + 1, out);
                    self.write_value_inner(clo.body, state, rec + 1, out);
                }
                out.push_str(" >");
            }
            Value::Native(nid) => {
                out.push_str("#<closure ");
                out.push_str(nid.name());
                out.push_str(" >");
            }
            Value::HostNative(hid) => {
                out.push_str("#<closure ");
                out.push_str(&self.host_procs[hid.0].name);
                out.push_str(" >");
            }
            Value::Continuation(_) => out.push_str("#<continuation>"),
            Value::Number(n) => {
                out.push(' ');
                out.push_str(&n.format_script());
                out.push(' ');
            }
            Value::Bool(b) => {
                out.push(' ');
                out.push_str(if b { "#t" } else { "#f" });
                out.push(' ');
            }
            Value::Char(ch) => write_char_literal(ch, out),
            Value::Symbol(sid) => write_symbol_literal(&self.symbols[sid.0], out),
            Value::Vector(vid) => {
                if !state.active_vecs.insert(vid) {
                    out.push_str(" ... ");
                    return;
                }
                out.push_str(" #(");
                for &elem in &self.vectors[vid.0] {
                    if state.truncated || out.len() >= MAX_WRITE_BYTES {
                        if !state.truncated {
                            out.push_str(" ... ");
                            state.truncated = true;
                        }
                        break;
                    }
                    self.write_value_inner(elem, state, rec + 1, out);
                }
                if !state.truncated {
                    out.push_str(") ");
                }
                state.active_vecs.remove(&vid);
            }
            Value::Port(_) => out.push_str("#<port>"),
            Value::Env(_) => out.push_str("#<environment>"),
            Value::Unspecified => out.push_str("#<unspecified>"),
            Value::SpecialForm(_) => {
                out.push_str("#<special form SpecialForm>");
            }
        }
    }
}

struct WriteState {
    opts: WriteOptions,
    depth: i32,
    active_pairs: BTreeSet<PairId>,
    active_vecs: BTreeSet<VecId>,
    truncated: bool,
}

/// Decodes a single CP1251 byte to its Unicode BMP `char` at a port I/O boundary.
#[inline]
pub(crate) fn cp1251_byte_to_char(b: u8) -> char {
    char::from_u32(u32::from(byte_to_utf16(b))).unwrap_or('\u{FFFD}')
}

/// Replaces `%s` placeholders in a retail format string sequentially with `args`.
fn format_retail_template(tmpl: &str, args: &[&str]) -> String {
    let mut out = String::with_capacity(tmpl.len() + 32);
    let mut rest = tmpl;
    let mut arg_idx = 0usize;
    while let Some(pos) = rest.find("%s") {
        out.push_str(&rest[..pos]);
        if let Some(&arg) = args.get(arg_idx) {
            out.push_str(arg);
            arg_idx += 1;
        }
        rest = &rest[pos + 2..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::NullHost;

    #[test]
    fn special_forms_closures_lexical_scoping_and_variadic_params() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // Default home-directory
        let home = vm.eval_str("home-directory", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(home), " \".\\\\\" ");

        // Shorthand define + recursion + if (only #f is falsy, '() is truthy)
        let res = vm
            .eval_str(
                "(define (fact n) (if (= n 0) 1 (* n (fact (- n 1)))))
                 (fact 6)",
                &mut host,
            )
            .unwrap();
        assert_eq!(res, Value::Number(ScriptNumber::from_i32(720, false)));

        let nil_is_truthy = vm.eval_str("(if '() 10 20)", &mut host).unwrap();
        assert_eq!(
            nil_is_truthy,
            Value::Number(ScriptNumber::from_i32(10, false))
        );
        let false_branch = vm.eval_str("(if #f 10 20)", &mut host).unwrap();
        assert_eq!(
            false_branch,
            Value::Number(ScriptNumber::from_i32(20, false))
        );
        let no_else = vm.eval_str("(if #f 10)", &mut host).unwrap();
        assert_eq!(no_else, Value::Unspecified);

        // Lexical closure + set! mutation + begin sequence
        let counter = vm
            .eval_str(
                "(define (make-counter start)
                   (lambda () (begin (set! start (+ start 1)) start)))
                 (define c (make-counter 10))
                 (list (c) (c) (c))",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(counter), "\r\n( 11  12  13 )");

        // Dotted rest parameter and single-symbol rest parameter
        let dotted = vm
            .eval_str(
                "((lambda (a b . rest) (cons (+ a b) rest)) 1 2 3 4)",
                &mut host,
            )
            .unwrap();
        assert_eq!(vm.write_value_utf8(dotted), "\r\n( 3  3  4 )");

        let all_rest = vm
            .eval_str("((lambda args args) 'a 'b)", &mut host)
            .unwrap();
        assert_eq!(vm.write_value_utf8(all_rest), "\r\n( a  b )");
        assert!(!vm.aborted());
    }

    #[test]
    fn call_cc_escape_and_multishot_reentry_and_apply_and_eval_envs() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // Escape continuation
        let esc = vm
            .eval_str(
                "(+ 1 (call-with-current-continuation (lambda (k) (+ 2 (k 40)))))",
                &mut host,
            )
            .unwrap();
        assert_eq!(esc, Value::Number(ScriptNumber::from_i32(41, false)));

        // Multi-shot re-entry continuation inside a single `(begin ...)` continuation frame
        let multi = vm
            .eval_str(
                "(begin
                   (define saved #f)
                   (define total 0)
                   (define v (+ 10 (call-with-current-continuation (lambda (k) (set! saved k) 1))))
                   (set! total (+ total v))
                   (if (< total 50) (saved 20) total))",
                &mut host,
            )
            .unwrap();
        // First pass: v = 11, total = 11 -> (saved 20) -> v = 30, total = 41 -> (saved 20) -> v = 30, total = 71.
        assert_eq!(multi, Value::Number(ScriptNumber::from_i32(71, false)));

        // apply spreading
        let applied = vm.eval_str("(apply + 1 2 '(3 4 5))", &mut host).unwrap();
        assert_eq!(applied, Value::Number(ScriptNumber::from_i32(15, false)));

        // eval in interaction-environment vs scheme-report-environment vs null-environment
        vm.eval_str("(define only-in-interaction 99)", &mut host);
        let in_inter = vm
            .eval_str(
                "(eval 'only-in-interaction (interaction-environment))",
                &mut host,
            )
            .unwrap();
        assert_eq!(in_inter, Value::Number(ScriptNumber::from_i32(99, false)));

        host.clear_diagnostics();
        let in_report = vm
            .eval_str(
                "(eval 'only-in-interaction (scheme-report-environment 5))",
                &mut host,
            )
            .unwrap();
        assert_eq!(in_report, Value::Unspecified);
        assert!(vm.aborted());
        assert!(host.diagnostics().iter().any(|d| d.code == 32));

        host.clear_diagnostics();
        let in_null = vm
            .eval_str("(eval '+ (null-environment 5))", &mut host)
            .unwrap();
        assert_eq!(in_null, Value::Unspecified);
        assert!(vm.aborted());
        assert!(host.diagnostics().iter().any(|d| d.code == 32));
    }

    #[test]
    fn custom_internal_macro_expand_hook_transforms_top_level_forms() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // Redefine internal-macro-expand to turn `(double x)` into `(+ x x)`.
        vm.eval_str(
            "(define (internal-macro-expand form)
               (if (pair? form)
                   (if (eq? (car form) 'double)
                       (list '+ (cadr form) (cadr form))
                       form)
                   form))",
            &mut host,
        );
        assert!(!vm.aborted());
        let doubled = vm.eval_str("(double 21)", &mut host).unwrap();
        assert_eq!(doubled, Value::Number(ScriptNumber::from_i32(42, false)));
    }

    #[test]
    fn deterministic_btreemap_keys_and_runtime_write_and_cycle_and_step_caps() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        vm.eval_str("(define Zeta 1) (define alpha 2) (define Mid 3)", &mut host);
        let keys = vm.env_binding_names(vm.interaction_env());
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
        assert!(keys.contains(&"zeta".to_string()));
        assert!(keys.contains(&"alpha".to_string()));
        assert!(keys.contains(&"mid".to_string()));

        // Runtime Sch_Write formats closures, special forms, ports, envs, unspecified.
        let v_plus = vm.eval_str("+", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(v_plus), "#<closure + >");
        let v_lam = vm.eval_str("(lambda (x) x)", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(v_lam), "#<closure  >");
        assert_eq!(
            vm.write_value_utf8_with(
                v_lam,
                WriteOptions {
                    dump_closures: true
                },
            ),
            "#<closure \r\n( x )\r\n( x ) >"
        );
        assert_eq!(
            vm.write_value_utf8(Value::SpecialForm(SpecialForm::If)),
            "#<special form SpecialForm>"
        );
        let v_port = vm.eval_str("(current-input-port)", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(v_port), "#<port>");
        let v_env = vm.eval_str("(interaction-environment)", &mut host).unwrap();
        assert_eq!(vm.write_value_utf8(v_env), "#<environment>");

        // Circular list write terminates cleanly via MAX_WRITE_DEPTH guard.
        let cyclic = vm
            .eval_str("(define p (cons 1 '())) (set-cdr! p p) p", &mut host)
            .unwrap();
        let written = vm.write_value_utf8(cyclic);
        assert!(written.contains("..."));

        // Runaway infinite loop aborts cleanly via max_steps.
        vm.set_max_steps(2000);
        host.clear_diagnostics();
        let res = vm
            .eval_str("(define (loop) (loop)) (loop)", &mut host)
            .unwrap();
        assert_eq!(res, Value::Unspecified);
        assert!(vm.aborted());
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.kind == VmDiagnosticKind::RuntimeLimit)
        );
    }

    #[test]
    fn malformed_special_forms_and_error_paths_report_exact_codes() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // Empty (begin) pops cleanly without aborting.
        assert_eq!(vm.eval_str("(begin)", &mut host).unwrap(), Value::Nil);
        assert!(!vm.aborted());
        assert!(host.diagnostics().is_empty());

        let expected_errors: &[(&str, i32)] = &[
            ("(quote)", 30),
            ("(if)", 30),
            ("(define)", 30),
            ("(define 123 4)", 10),
            ("(set!)", 30),
            ("(set! 5 6)", 10),
            ("(set! unbound-var 1)", 32),
            ("(eval 1)", 30),
            ("(eval 1 2)", 2),
            ("(call-with-current-continuation)", 30),
            ("(apply)", 33),
            ("(apply +)", 33),
            ("(apply + 1 2)", 25),
            ("(+ 1 . 2)", 17),
            ("(1 2 3)", 29),
            ("(() 1)", 31),
            ("((lambda (1) 2) 3)", 26),
            ("((lambda (a b) a) 1)", 27),
            ("((lambda (a) a) 1 2)", 28),
            ("(call-with-current-continuation (lambda (k) (k)))", 33),
        ];

        for &(snippet, expected_code) in expected_errors {
            host.clear_diagnostics();
            host.clear_output();
            let res = vm.eval_str(snippet, &mut host).unwrap();
            assert_eq!(res, Value::Unspecified, "snippet `{snippet}` should abort");
            assert!(vm.aborted(), "snippet `{snippet}` should set aborted");
            assert!(
                host.diagnostics().iter().any(|d| d.code == expected_code),
                "snippet `{snippet}` expected code {expected_code}, got {:?}",
                host.diagnostics()
            );
            if snippet == "(apply + 1 2)" {
                // Finding 10 regression: apply stack dump preserves evaluated args before msg 25.
                assert!(host.stderr_utf8().contains("#<closure + >"));
            }
        }

        // Zero-rest dotted parameter call `((lambda (a . r) r) 1)` -> `()`
        let zero_rest = vm.eval_str("((lambda (a . r) r) 1)", &mut host).unwrap();
        assert_eq!(zero_rest, Value::Nil);
        assert!(!vm.aborted());

        // Multi-statement closure calls do not leak pairs per invocation (finding 9).
        vm.eval_str("(define (multi x) (set! x (+ x 1)) x)", &mut host);
        let pairs_before = vm.pairs.len();
        for _ in 0..10 {
            let v = vm.eval_str("(multi 5)", &mut host).unwrap();
            assert_eq!(v, Value::Number(ScriptNumber::from_i32(6, false)));
        }
        // Only the parsed `(multi 5)` pairs are allocated; closure body itself adds zero pairs.
        let pairs_after = vm.pairs.len();
        assert!(pairs_after - pairs_before <= 25);

        // Non-tail recursion triggers max_frames limit cleanly.
        vm.set_max_frames(32);
        host.clear_diagnostics();
        let _ = vm.eval_str("(define (deep n) (+ 1 (deep (+ n 1)))) (deep 0)", &mut host);
        assert!(vm.aborted());
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.kind == VmDiagnosticKind::RuntimeLimit)
        );
        vm.set_max_frames(DEFAULT_MAX_FRAMES);

        // Host native returning Err aborts cleanly with diagnostic code 1.
        vm.register_host_native("fail-host", 99);
        host.clear_diagnostics();
        let res = vm.eval_str("(fail-host 1)", &mut host).unwrap();
        assert_eq!(res, Value::Unspecified);
        assert!(vm.aborted());
        assert!(
            host.diagnostics()
                .iter()
                .any(|d| d.code == 1 && d.message.contains("fail-host"))
        );
    }

    #[test]
    fn write_and_equal_handle_long_lists_two_branch_cycles_and_shared_dags() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        // Finding 1: 2-branch cyclic vector terminates immediately (including inside stack dump!).
        let cyc_vec = vm
            .eval_str(
                "(define v (make-vector 2 0))
                 (vector-set! v 0 v)
                 (vector-set! v 1 v)
                 v",
                &mut host,
            )
            .unwrap();
        let cyc_vec_str = vm.write_value_utf8(cyc_vec);
        assert_eq!(cyc_vec_str, " #( ...  ... ) ");
        // Triggering an error with the cyclic vector on the stack must not hang stack dump.
        host.clear_diagnostics();
        let _ = vm.eval_str("(+ v)", &mut host);
        assert!(vm.aborted());

        // Finding 1: 40-step binary DAG hits MAX_WRITE_BYTES cleanly without hanging.
        let dag = vm
            .eval_str(
                "(define d (cons 1 1))
                 (define (grow n p) (if (= n 0) p (grow (- n 1) (cons p p))))
                 (grow 35 d)",
                &mut host,
            )
            .unwrap();
        let dag_str = vm.write_value_utf8(dag);
        assert!(dag_str.len() <= MAX_WRITE_BYTES + 64);
        assert!(dag_str.contains("..."));

        // Finding 1 & 2: Valid 1,500-element flat list writes completely and compares equal.
        let elems: Vec<Value> = (0..1500)
            .map(|i| Value::Number(ScriptNumber::from_i32(i, false)))
            .collect();
        let list_a = vm.make_list(&elems);
        let list_b = vm.make_list(&elems);
        assert!(vm.values_equal(list_a, list_b));
        let long_str = vm.write_value_utf8(list_a);
        assert!(!long_str.contains("..."));
        assert!(long_str.contains(" 1499 )"));

        // Finding 2: Two identical 40-step shared DAGs compare equal in O(40) steps, not 2^40!
        let dag_eq = vm
            .eval_str(
                "(define (mk n) (if (= n 0) 1 (begin (define sub (mk (- n 1))) (cons sub sub))))
                 (equal? (mk 40) (mk 40))",
                &mut host,
            )
            .unwrap();
        assert_eq!(dag_eq, Value::Bool(true));
        assert!(!vm.aborted());

        // Finding 2: Bisimilar cyclic pairs compare equal without hanging.
        let cyc_eq = vm
            .eval_str(
                "(define c1 (cons 7 '())) (set-cdr! c1 c1)
                 (define c2 (cons 7 '())) (set-cdr! c2 c2)
                 (equal? c1 c2)",
                &mut host,
            )
            .unwrap();
        assert_eq!(cyc_eq, Value::Bool(true));
    }

    #[test]
    fn eval_bytes_resets_stale_aborted_on_empty_or_comment_input() {
        let mut vm = ScriptVm::new();
        let mut host = NullHost::new();

        let _ = vm.eval_str("(exception 99)", &mut host);
        assert!(vm.aborted());
        assert_eq!(vm.exception_values().len(), 1);

        assert_eq!(vm.eval_bytes(b"", &mut host), None);
        assert!(!vm.aborted());
        assert!(vm.exception_values().is_empty());

        let _ = vm.eval_str("unbound_sym_xyz", &mut host);
        assert!(vm.aborted());
        assert_eq!(vm.eval_bytes(b"; comment only\n", &mut host), None);
        assert!(!vm.aborted());
    }
}
