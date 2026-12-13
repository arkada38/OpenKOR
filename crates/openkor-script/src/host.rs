//! Thin [`ScriptHost`] trait seam isolating VFS/file/stdio ports, diagnostics,
//! and extensible Stage 4 engine/world/UI native dispatch from [`ScriptVm`].
//!
//! All host port handles are opaque `u32` IDs owned by the host implementation,
//! avoiding `'static` trait-object lifetime conflicts and `Rc<RefCell<...>>` while
//! keeping `openkor-script` 100% pure Rust (`#![forbid(unsafe_code)]`) with zero direct
//! OS filesystem I/O and deterministic `BTreeMap` storage.

use std::collections::{BTreeMap, VecDeque};

use openkor_formats::cp1251::decode_cp1251;
use openkor_vfs::Vfs;

use crate::reader::{ByteSource, ScriptDiagnostic, ScriptDiagnosticKind, SdteSource};
use crate::vm::{ScriptVm, Value};

/// Category of a diagnostic emitted during VM execution or script parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmDiagnosticKind {
    /// Retail internal error (`ERROR_TABLE`, e.g. code 2 type error, code 12 empty stack).
    Error,
    /// Retail VM runtime message (`MESSAGE_TABLE`, codes 1..33).
    Message,
    /// Reader syntax diagnostic (`ScriptDiagnosticKind::ReaderSyntax`).
    ReaderSyntax,
    /// Number parser syntax diagnostic (`ScriptDiagnosticKind::NumberSyntax`).
    NumberSyntax,
    /// Rational zero-denominator diagnostic.
    ZeroDenominator,
    /// BigInt limb-cap diagnostic.
    BigIntRange,
    /// Step or frame limit reached (DoS/runaway-loop protection).
    RuntimeLimit,
}

/// Structured diagnostic delivered to [`ScriptHost::on_diagnostic`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmDiagnostic {
    pub kind: VmDiagnosticKind,
    pub code: i32,
    pub severity: i32,
    pub message: String,
}

impl VmDiagnostic {
    /// Converts a reader/number [`ScriptDiagnostic`] into a [`VmDiagnostic`].
    #[must_use]
    pub fn from_script_diagnostic(diag: &ScriptDiagnostic) -> Self {
        let (kind, code, severity) = match diag.kind {
            ScriptDiagnosticKind::ReaderSyntax => (VmDiagnosticKind::ReaderSyntax, 20, 768),
            ScriptDiagnosticKind::NumberSyntax => (VmDiagnosticKind::NumberSyntax, 20, 768),
            ScriptDiagnosticKind::ZeroDenominator => (VmDiagnosticKind::ZeroDenominator, 20, 1),
            ScriptDiagnosticKind::BigIntRange => (VmDiagnosticKind::BigIntRange, 20, 1),
        };
        let message = if diag.line_bytes.is_empty() {
            diag.message.to_string()
        } else {
            format!("{} {}", diag.message, decode_cp1251(&diag.line_bytes))
        };
        Self {
            kind,
            code,
            severity,
            message,
        }
    }
}

/// Owned byte source over a `Vec<u8>`.
#[derive(Debug, Clone)]
struct VecByteSource {
    data: Vec<u8>,
    pos: usize,
}

impl ByteSource for VecByteSource {
    fn read_byte(&mut self) -> Option<u8> {
        let &b = self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
}

/// In-memory input port applying retail `"SDTE"` stream decryption exactly once on open.
#[derive(Debug, Clone)]
pub struct MemoryInputPort {
    source: SdteSource<VecByteSource>,
    peeked: Option<u8>,
    closed: bool,
}

impl MemoryInputPort {
    /// Wraps raw file bytes (plain or `"SDTE"`-encrypted) as a streaming input port.
    #[must_use]
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            source: SdteSource::new(VecByteSource {
                data: bytes,
                pos: 0,
            }),
            peeked: None,
            closed: false,
        }
    }

    /// Reads the next decrypted byte, or `None` at EOF / when closed.
    pub fn read_byte(&mut self) -> Option<u8> {
        if self.closed {
            return None;
        }
        if let Some(b) = self.peeked.take() {
            return Some(b);
        }
        self.source.read_byte()
    }

    /// Peeks the next decrypted byte without consuming it.
    pub fn peek_byte(&mut self) -> Option<u8> {
        if self.closed {
            return None;
        }
        if self.peeked.is_none() {
            self.peeked = self.source.read_byte();
        }
        self.peeked
    }

    /// Returns `true` if at least one byte can be read without hitting EOF.
    pub fn char_ready(&mut self) -> bool {
        self.peek_byte().is_some()
    }

    /// Marks the port closed; subsequent reads return `None`.
    pub fn close(&mut self) {
        self.closed = true;
        self.peeked = None;
    }
}

/// Thin host seam for VFS/file ports, standard streams, diagnostics, and Stage 4 host natives.
pub trait ScriptHost {
    /// Opens an input file and returns an opaque host port handle (`u32`).
    fn open_input_file(&mut self, path: &str) -> Result<u32, String>;

    /// Opens an output file and returns an opaque host port handle (`u32`).
    fn open_output_file(&mut self, path: &str) -> Result<u32, String>;

    /// Reads one raw CP1251 byte from an opened host input port (`None` at EOF or closed).
    fn port_read_byte(&mut self, handle: u32) -> Option<u8>;

    /// Writes raw CP1251 bytes to an opened host output port.
    fn port_write_bytes(&mut self, handle: u32, bytes: &[u8]);

    /// Returns `true` if the host input port has a byte ready before EOF.
    fn port_char_ready(&mut self, handle: u32) -> bool;

    /// Closes an opened host input or output port.
    fn port_close(&mut self, handle: u32);

    /// Reads one raw CP1251 byte from standard input.
    fn stdin_read_byte(&mut self) -> Option<u8> {
        None
    }

    /// Returns `true` if standard input has a byte ready.
    fn stdin_char_ready(&mut self) -> bool {
        false
    }

    /// Writes raw CP1251 bytes to standard output.
    fn stdout_write_bytes(&mut self, _bytes: &[u8]) {}

    /// Writes raw CP1251 bytes to standard error (VM diagnostics and stack dumps).
    fn stderr_write_bytes(&mut self, _bytes: &[u8]) {}

    /// Receives structured VM and reader diagnostics.
    fn on_diagnostic(&mut self, _diag: &VmDiagnostic) {}

    /// Dispatches a Stage 4 custom engine/world/UI native registered via
    /// [`ScriptVm::register_host_native`].
    fn call_host_native(
        &mut self,
        proc_id: u32,
        name: &str,
        _args: &[Value],
        _vm: &mut ScriptVm,
    ) -> Result<Value, String> {
        Err(format!("unhandled host native `{name}` (id {proc_id})"))
    }
}

/// Normalizes a virtual file key (slashes + ASCII lowercase) for case-insensitive deterministic lookup.
fn normalize_key(path: &str) -> String {
    path.replace('\\', "/").to_ascii_lowercase()
}

/// Headless in-memory [`ScriptHost`] with deterministic `BTreeMap` virtual files and stream capture.
#[derive(Debug, Default)]
pub struct NullHost {
    next_handle: u32,
    virtual_files: BTreeMap<String, Vec<u8>>,
    input_ports: BTreeMap<u32, MemoryInputPort>,
    output_ports: BTreeMap<u32, String>,
    output_files: BTreeMap<String, Vec<u8>>,
    stdin: VecDeque<u8>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    diagnostics: Vec<VmDiagnostic>,
}

impl NullHost {
    /// Creates an empty in-memory host.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_handle: 1,
            ..Self::default()
        }
    }

    fn alloc_handle(&mut self) -> u32 {
        if self.next_handle == 0 {
            self.next_handle = 1;
        }
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        h
    }

    /// Registers an in-memory virtual input file (plain or `"SDTE"`-encrypted CP1251 bytes).
    pub fn add_file(&mut self, path: &str, bytes: impl Into<Vec<u8>>) {
        self.virtual_files.insert(normalize_key(path), bytes.into());
    }

    /// Replaces standard input bytes available to `read-char`/`peek-char`/`read`.
    pub fn set_stdin(&mut self, bytes: impl Into<Vec<u8>>) {
        self.stdin = VecDeque::from(bytes.into());
    }

    /// Returns raw CP1251 bytes written to standard output.
    #[must_use]
    pub fn stdout_bytes(&self) -> &[u8] {
        &self.stdout
    }

    /// Decodes captured standard output CP1251 bytes into UTF-8.
    #[must_use]
    pub fn stdout_utf8(&self) -> String {
        decode_cp1251(&self.stdout)
    }

    /// Returns raw CP1251 bytes written to standard error.
    #[must_use]
    pub fn stderr_bytes(&self) -> &[u8] {
        &self.stderr
    }

    /// Decodes captured standard error CP1251 bytes into UTF-8.
    #[must_use]
    pub fn stderr_utf8(&self) -> String {
        decode_cp1251(&self.stderr)
    }

    /// Returns raw CP1251 bytes written to an output file opened via `open-output-file`.
    #[must_use]
    pub fn output_file(&self, path: &str) -> Option<&[u8]> {
        self.output_files
            .get(&normalize_key(path))
            .map(Vec::as_slice)
    }

    /// Decodes captured output file CP1251 bytes into UTF-8.
    #[must_use]
    pub fn output_file_utf8(&self, path: &str) -> Option<String> {
        self.output_file(path).map(decode_cp1251)
    }

    /// Returns all recorded VM and reader diagnostics in emission order.
    #[must_use]
    pub fn diagnostics(&self) -> &[VmDiagnostic] {
        &self.diagnostics
    }

    /// Clears captured diagnostics.
    pub fn clear_diagnostics(&mut self) {
        self.diagnostics.clear();
    }

    /// Clears captured stdout/stderr buffers.
    pub fn clear_output(&mut self) {
        self.stdout.clear();
        self.stderr.clear();
    }

    fn insert_input_port(&mut self, bytes: Vec<u8>) -> u32 {
        let handle = self.alloc_handle();
        self.input_ports.insert(handle, MemoryInputPort::new(bytes));
        handle
    }
}

impl ScriptHost for NullHost {
    fn open_input_file(&mut self, path: &str) -> Result<u32, String> {
        let key = normalize_key(path);
        let bytes = self
            .virtual_files
            .get(&key)
            .cloned()
            .ok_or_else(|| format!("file not found: {path}"))?;
        Ok(self.insert_input_port(bytes))
    }

    fn open_output_file(&mut self, path: &str) -> Result<u32, String> {
        if path.is_empty() {
            return Err("empty output path".to_string());
        }
        let key = normalize_key(path);
        self.output_files.insert(key.clone(), Vec::new());
        let handle = self.alloc_handle();
        self.output_ports.insert(handle, key);
        Ok(handle)
    }

    fn port_read_byte(&mut self, handle: u32) -> Option<u8> {
        self.input_ports.get_mut(&handle)?.read_byte()
    }

    fn port_write_bytes(&mut self, handle: u32, bytes: &[u8]) {
        if let Some(key) = self.output_ports.get(&handle)
            && let Some(buf) = self.output_files.get_mut(key)
        {
            buf.extend_from_slice(bytes);
        }
    }

    fn port_char_ready(&mut self, handle: u32) -> bool {
        self.input_ports
            .get_mut(&handle)
            .is_some_and(MemoryInputPort::char_ready)
    }

    fn port_close(&mut self, handle: u32) {
        self.input_ports.remove(&handle);
        self.output_ports.remove(&handle);
    }

    fn stdin_read_byte(&mut self) -> Option<u8> {
        self.stdin.pop_front()
    }

    fn stdin_char_ready(&mut self) -> bool {
        !self.stdin.is_empty()
    }

    fn stdout_write_bytes(&mut self, bytes: &[u8]) {
        self.stdout.extend_from_slice(bytes);
    }

    fn stderr_write_bytes(&mut self, bytes: &[u8]) {
        self.stderr.extend_from_slice(bytes);
    }

    fn on_diagnostic(&mut self, diag: &VmDiagnostic) {
        self.diagnostics.push(diag.clone());
    }
}

/// [`ScriptHost`] reading input files through a case-insensitive [`openkor_vfs::Vfs`]
/// (Windows, Linux `ext4`, macOS, and Android scoped-storage safe) while capturing
/// output files, stdio streams, and diagnostics in memory.
pub struct VfsHost<'a, V: Vfs + ?Sized> {
    vfs: &'a V,
    inner: NullHost,
}

impl<'a, V: Vfs + ?Sized> VfsHost<'a, V> {
    /// Creates a new [`VfsHost`] backed by `vfs` for input file reads.
    #[must_use]
    pub fn new(vfs: &'a V) -> Self {
        Self {
            vfs,
            inner: NullHost::new(),
        }
    }

    /// Replaces standard input bytes available to `read-char`/`peek-char`/`read`.
    pub fn set_stdin(&mut self, bytes: impl Into<Vec<u8>>) {
        self.inner.set_stdin(bytes);
    }

    /// Returns raw CP1251 bytes written to standard output.
    #[must_use]
    pub fn stdout_bytes(&self) -> &[u8] {
        self.inner.stdout_bytes()
    }

    /// Decodes captured standard output CP1251 bytes into UTF-8.
    #[must_use]
    pub fn stdout_utf8(&self) -> String {
        self.inner.stdout_utf8()
    }

    /// Returns raw CP1251 bytes written to standard error.
    #[must_use]
    pub fn stderr_bytes(&self) -> &[u8] {
        self.inner.stderr_bytes()
    }

    /// Returns raw CP1251 bytes written to an output file opened via `open-output-file`.
    #[must_use]
    pub fn output_file(&self, path: &str) -> Option<&[u8]> {
        self.inner.output_file(path)
    }

    /// Decodes captured output file CP1251 bytes into UTF-8.
    #[must_use]
    pub fn output_file_utf8(&self, path: &str) -> Option<String> {
        self.inner.output_file_utf8(path)
    }

    /// Returns all recorded VM and reader diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> &[VmDiagnostic] {
        self.inner.diagnostics()
    }

    /// Clears recorded diagnostics.
    pub fn clear_diagnostics(&mut self) {
        self.inner.clear_diagnostics();
    }
}

impl<V: Vfs + ?Sized> ScriptHost for VfsHost<'_, V> {
    fn open_input_file(&mut self, path: &str) -> Result<u32, String> {
        let bytes = self.vfs.read(path).map_err(|err| err.to_string())?;
        Ok(self.inner.insert_input_port(bytes))
    }

    fn open_output_file(&mut self, path: &str) -> Result<u32, String> {
        self.inner.open_output_file(path)
    }

    fn port_read_byte(&mut self, handle: u32) -> Option<u8> {
        self.inner.port_read_byte(handle)
    }

    fn port_write_bytes(&mut self, handle: u32, bytes: &[u8]) {
        self.inner.port_write_bytes(handle, bytes);
    }

    fn port_char_ready(&mut self, handle: u32) -> bool {
        self.inner.port_char_ready(handle)
    }

    fn port_close(&mut self, handle: u32) {
        self.inner.port_close(handle);
    }

    fn stdin_read_byte(&mut self) -> Option<u8> {
        self.inner.stdin_read_byte()
    }

    fn stdin_char_ready(&mut self) -> bool {
        self.inner.stdin_char_ready()
    }

    fn stdout_write_bytes(&mut self, bytes: &[u8]) {
        self.inner.stdout_write_bytes(bytes);
    }

    fn stderr_write_bytes(&mut self, bytes: &[u8]) {
        self.inner.stderr_write_bytes(bytes);
    }

    fn on_diagnostic(&mut self, diag: &VmDiagnostic) {
        self.inner.on_diagnostic(diag);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::encrypt_sdte_slice;
    use openkor_formats::cp1251::encode_cp1251;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn memory_input_port_decrypts_sdte_once_and_supports_peek_and_close() {
        let plain = encode_cp1251("(груз \"Дальнобойщики\")");
        let cipher = encrypt_sdte_slice(&plain);
        let mut port = MemoryInputPort::new(cipher);
        assert!(port.char_ready());
        assert_eq!(port.peek_byte(), Some(b'('));
        assert_eq!(port.peek_byte(), Some(b'('));

        let mut out = Vec::new();
        while let Some(b) = port.read_byte() {
            out.push(b);
        }
        assert_eq!(out, plain);
        assert!(!port.char_ready());
        assert_eq!(port.peek_byte(), None);

        let mut closable = MemoryInputPort::new(b"abc".to_vec());
        assert_eq!(closable.read_byte(), Some(b'a'));
        closable.close();
        assert!(!closable.char_ready());
        assert_eq!(closable.read_byte(), None);
    }

    #[test]
    fn vfs_host_reads_case_insensitive_plain_and_sdte_and_captures_outputs() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").unwrap();
        let cyrillic = encode_cp1251("\"Привет\"");
        vfs.write("ENV/Plain.sch", &cyrillic).unwrap();
        vfs.write("ENV/Secret.sch", &encrypt_sdte_slice(&cyrillic))
            .unwrap();

        let mut host = VfsHost::new(&vfs);
        let h1 = host.open_input_file("env\\PLAIN.SCH").unwrap();
        let mut got1 = Vec::new();
        while let Some(b) = host.port_read_byte(h1) {
            got1.push(b);
        }
        assert_eq!(got1, cyrillic);

        let h2 = host.open_input_file("env/secret.sch").unwrap();
        let mut got2 = Vec::new();
        while let Some(b) = host.port_read_byte(h2) {
            got2.push(b);
        }
        assert_eq!(got2, cyrillic);

        assert!(host.open_input_file("missing.sch").is_err());

        let out_h = host.open_output_file("Out/Log.txt").unwrap();
        host.port_write_bytes(out_h, &cyrillic);
        host.port_close(out_h);
        host.port_write_bytes(out_h, b"ignored");
        assert_eq!(
            host.output_file_utf8("out\\log.txt").as_deref(),
            Some("\"Привет\"")
        );
    }

    #[test]
    fn null_host_handles_virtual_files_stdio_and_diagnostics() {
        let mut host = NullHost::new();
        host.add_file("Test/Data.sch", b"42".to_vec());
        let h = host.open_input_file("test\\data.sch").unwrap();
        assert!(host.port_char_ready(h));
        assert_eq!(host.port_read_byte(h), Some(b'4'));
        assert_eq!(host.port_read_byte(h), Some(b'2'));
        assert!(!host.port_char_ready(h));
        host.port_close(h);
        assert!(!host.input_ports.contains_key(&h));
        let oh = host.open_output_file("out.bin").unwrap();
        host.port_write_bytes(oh, b"ok");
        host.port_close(oh);
        assert!(!host.output_ports.contains_key(&oh));
        host.port_write_bytes(oh, b"ignored");
        assert_eq!(host.output_file("out.bin"), Some(b"ok".as_slice()));

        host.set_stdin(b"XY".to_vec());
        assert!(host.stdin_char_ready());
        assert_eq!(host.stdin_read_byte(), Some(b'X'));
        host.stdout_write_bytes(&encode_cp1251("ОК"));
        assert_eq!(host.stdout_utf8(), "ОК");

        host.on_diagnostic(&VmDiagnostic {
            kind: VmDiagnosticKind::Message,
            code: 8,
            severity: 256,
            message: "**** [008] Can not open file foo".to_string(),
        });
        assert_eq!(host.diagnostics().len(), 1);
        host.clear_diagnostics();
        assert!(host.diagnostics().is_empty());
    }
}
