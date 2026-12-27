//! Dynamic Steamworks flat-API loader and stateful `ISteamUserStats` session.
//!
//! All Win32 `kernel32` imports use `extern "system"` (`stdcall` on `i686`), while all Steamworks
//! flat-API function pointers strictly use `extern "C"` (`cdecl`).

use std::collections::{BTreeSet, VecDeque};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

use crate::discovery::matches_host_arch;
use crate::protocol::{BridgeCommand, KNOWN_ACHIEVEMENTS, KNOWN_STATS, stat_thresholds};

const STEAM_ERR_MSG_LEN: usize = 1024;
const MAX_PENDING_OPS: usize = 256;
const MAX_WAIT_TICKS: u32 = 600;

/// Opaque Steamworks `ISteamUserStats` pointer.
#[repr(C)]
pub struct ISteamUserStats {
    _private: [u8; 0],
}

type InitFlatFn = unsafe extern "C" fn(*mut c_char) -> i32;
type InitBoolFn = unsafe extern "C" fn() -> bool;
type VoidFn = unsafe extern "C" fn();
type UserStatsFn = unsafe extern "C" fn() -> *mut ISteamUserStats;
type RequestCurrentStatsFn = unsafe extern "C" fn(*mut ISteamUserStats) -> bool;
type GetStatInt32Fn = unsafe extern "C" fn(*mut ISteamUserStats, *const c_char, *mut i32) -> bool;
type SetStatInt32Fn = unsafe extern "C" fn(*mut ISteamUserStats, *const c_char, i32) -> bool;
type GetAchievementFn =
    unsafe extern "C" fn(*mut ISteamUserStats, *const c_char, *mut bool) -> bool;
type SetAchievementFn = unsafe extern "C" fn(*mut ISteamUserStats, *const c_char) -> bool;
type StoreStatsFn = unsafe extern "C" fn(*mut ISteamUserStats) -> bool;
type GetNumAchievementsFn = unsafe extern "C" fn(*mut ISteamUserStats) -> u32;
type GetAchievementNameFn = unsafe extern "C" fn(*mut ISteamUserStats, u32) -> *const c_char;

enum InitKind {
    Flat(InitFlatFn),
    Bool(InitBoolFn),
}

struct SteamSymbols {
    init: InitKind,
    shutdown: VoidFn,
    run_callbacks: VoidFn,
    user_stats: UserStatsFn,
    request_current_stats: Option<RequestCurrentStatsFn>,
    get_stat_i32: GetStatInt32Fn,
    set_stat_i32: SetStatInt32Fn,
    get_achievement: GetAchievementFn,
    set_achievement: SetAchievementFn,
    store_stats: StoreStatsFn,
    get_num_achievements: Option<GetNumAchievementsFn>,
    get_achievement_name: Option<GetAchievementNameFn>,
}

#[cfg(unix)]
mod sys {
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    const RTLD_LAZY: c_int = 0x1;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 0x4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0x0;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub struct DynamicLibrary {
        handle: *mut c_void,
    }

    impl DynamicLibrary {
        #[cfg(test)]
        pub fn null() -> Self {
            Self {
                handle: std::ptr::null_mut(),
            }
        }

        pub fn open(path: &Path) -> Result<Self, String> {
            let cpath = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| "library path contains NUL byte".to_owned())?;
            // SAFETY: `cpath` is a valid NUL-terminated path string. `RTLD_LAZY | RTLD_LOCAL`
            // keeps Steamworks symbols isolated to this handle.
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if handle.is_null() {
                return Err(format!("dlopen failed for {}", path.display()));
            }
            Ok(Self { handle })
        }

        pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
            let cname = CString::new(name).ok()?;
            // SAFETY: `self.handle` is a live `dlopen` handle and `cname` is NUL-terminated.
            let ptr = unsafe { dlsym(self.handle, cname.as_ptr()) };
            (!ptr.is_null()).then_some(ptr)
        }
    }

    impl Drop for DynamicLibrary {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `dlopen` and is closed once on drop.
                let _ = unsafe { dlclose(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::{CString, c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }

    pub struct DynamicLibrary {
        handle: *mut c_void,
    }

    impl DynamicLibrary {
        #[cfg(test)]
        pub fn null() -> Self {
            Self {
                handle: std::ptr::null_mut(),
            }
        }

        pub fn open(path: &Path) -> Result<Self, String> {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            if wide.contains(&0) {
                return Err("library path contains NUL word".to_owned());
            }
            wide.push(0);
            // SAFETY: `wide` is a NUL-terminated UTF-16 path.
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            if handle.is_null() {
                return Err(format!("LoadLibraryW failed for {}", path.display()));
            }
            Ok(Self { handle })
        }

        pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
            let cname = CString::new(name).ok()?;
            // SAFETY: `self.handle` is a live `HMODULE` and `cname` is NUL-terminated ASCII.
            let ptr = unsafe { GetProcAddress(self.handle, cname.as_ptr()) };
            (!ptr.is_null()).then_some(ptr)
        }
    }

    impl Drop for DynamicLibrary {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `LoadLibraryW` and is freed once on drop.
                let _ = unsafe { FreeLibrary(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

use sys::DynamicLibrary;

macro_rules! load_fn {
    ($lib:expr, $name:expr, $ty:ty) => {{
        $lib.symbol($name).map(|ptr| {
            // SAFETY: Steamworks flat-API symbols export the exact `extern "C"` C ABI signature
            // specified by `$ty` (verified against Steamworks SDK headers and `Steam.cpp`).
            unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
        })
    }};
}

impl SteamSymbols {
    fn load(lib: &DynamicLibrary) -> Option<Self> {
        let init = if let Some(f) = load_fn!(lib, "SteamAPI_InitFlat", InitFlatFn) {
            InitKind::Flat(f)
        } else if let Some(f) = load_fn!(lib, "SteamAPI_InitSafe", InitBoolFn) {
            InitKind::Bool(f)
        } else {
            InitKind::Bool(load_fn!(lib, "SteamAPI_Init", InitBoolFn)?)
        };

        let user_stats = load_fn!(lib, "SteamAPI_SteamUserStats_v013", UserStatsFn)
            .or_else(|| load_fn!(lib, "SteamAPI_SteamUserStats_v012", UserStatsFn))
            .or_else(|| load_fn!(lib, "SteamAPI_SteamUserStats_v011", UserStatsFn))?;

        Some(Self {
            init,
            shutdown: load_fn!(lib, "SteamAPI_Shutdown", VoidFn)?,
            run_callbacks: load_fn!(lib, "SteamAPI_RunCallbacks", VoidFn)?,
            user_stats,
            request_current_stats: load_fn!(
                lib,
                "SteamAPI_ISteamUserStats_RequestCurrentStats",
                RequestCurrentStatsFn
            ),
            get_stat_i32: load_fn!(lib, "SteamAPI_ISteamUserStats_GetStatInt32", GetStatInt32Fn)?,
            set_stat_i32: load_fn!(lib, "SteamAPI_ISteamUserStats_SetStatInt32", SetStatInt32Fn)?,
            get_achievement: load_fn!(
                lib,
                "SteamAPI_ISteamUserStats_GetAchievement",
                GetAchievementFn
            )?,
            set_achievement: load_fn!(
                lib,
                "SteamAPI_ISteamUserStats_SetAchievement",
                SetAchievementFn
            )?,
            store_stats: load_fn!(lib, "SteamAPI_ISteamUserStats_StoreStats", StoreStatsFn)?,
            get_num_achievements: load_fn!(
                lib,
                "SteamAPI_ISteamUserStats_GetNumAchievements",
                GetNumAchievementsFn
            ),
            get_achievement_name: load_fn!(
                lib,
                "SteamAPI_ISteamUserStats_GetAchievementName",
                GetAchievementNameFn
            ),
        })
    }
}

/// Outcome of attempting to load and initialize Steamworks from a candidate library.
pub enum OpenOutcome {
    Connected(SteamSession),
    /// Candidate had wrong architecture or lacked required flat-API symbols; caller may try next.
    Incompatible(String),
    /// Candidate was a valid Steamworks library, but `SteamAPI_Init*` failed (e.g. Steam not running).
    InitFailed(String),
}

#[derive(Debug, Clone)]
enum PendingOpKind {
    Unlock(String),
    Add { stat: String, delta: i32 },
    Raise { stat: String, value: i32 },
}

#[derive(Debug, Clone)]
struct PendingOp {
    kind: PendingOpKind,
    wait_ticks: u32,
}

enum OpOutcome {
    Done,
    Wait,
}

/// Snapshot of currently achieved IDs and readable integer stats from Steam.
#[derive(Debug, Clone, Default)]
pub struct SteamSnapshot {
    pub unlocked: Vec<String>,
    pub stats: Vec<(String, i32)>,
}

/// Active Steamworks session. Calls `SteamAPI_Shutdown` before unloading the dynamic library.
pub struct SteamSession {
    symbols: SteamSymbols,
    stats_ptr: *mut ISteamUserStats,
    read_only: bool,
    stats_dirty: bool,
    shutdown_called: bool,
    pending: VecDeque<PendingOp>,
    // Kept LAST so `Drop::drop` runs `SteamAPI_Shutdown` while `_lib` is still loaded.
    _lib: DynamicLibrary,
}

impl SteamSession {
    /// Attempts to validate, load, and initialize Steamworks from `path`.
    ///
    /// Expects `SteamAppId`/`SteamGameId` to have already been configured in the environment.
    pub fn open(path: &Path, read_only: bool) -> OpenOutcome {
        if !matches_host_arch(path) {
            return OpenOutcome::Incompatible(format!(
                "architecture mismatch for {}",
                path.display()
            ));
        }
        let lib = match DynamicLibrary::open(path) {
            Ok(lib) => lib,
            Err(err) => return OpenOutcome::Incompatible(err),
        };
        let Some(symbols) = SteamSymbols::load(&lib) else {
            return OpenOutcome::Incompatible(format!(
                "missing required Steamworks flat-API symbols in {}",
                path.display()
            ));
        };

        match symbols.init {
            InitKind::Flat(init_flat) => {
                let mut err_buf = [0 as c_char; STEAM_ERR_MSG_LEN];
                // SAFETY: `err_buf` is a 1024-byte writable `SteamErrMsg` buffer.
                let rc = unsafe { init_flat(err_buf.as_mut_ptr()) };
                if rc != 0 {
                    // Ensure NUL-termination before reading diagnostic string.
                    err_buf[STEAM_ERR_MSG_LEN - 1] = 0;
                    // SAFETY: `err_buf` is NUL-terminated.
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                        .to_string_lossy()
                        .into_owned();
                    return OpenOutcome::InitFailed(format!("SteamAPI_InitFlat rc={rc}: {msg}"));
                }
            }
            InitKind::Bool(init_bool) => {
                // SAFETY: Standard Steamworks `SteamAPI_InitSafe` / `SteamAPI_Init` entrypoint.
                if !unsafe { init_bool() } {
                    return OpenOutcome::InitFailed("SteamAPI_Init returned false".to_owned());
                }
            }
        }

        // SAFETY: Steamworks initialized successfully above.
        let stats_ptr = unsafe { (symbols.user_stats)() };
        if stats_ptr.is_null() {
            // SAFETY: Matching shutdown for the successful init above.
            unsafe { (symbols.shutdown)() };
            return OpenOutcome::InitFailed("ISteamUserStats returned null".to_owned());
        }

        if let Some(req) = symbols.request_current_stats {
            // SAFETY: Optional SDK <= 1.60 call to request initial user stats on live `stats_ptr`.
            let _ = unsafe { req(stats_ptr) };
        }

        OpenOutcome::Connected(Self {
            symbols,
            stats_ptr,
            read_only,
            stats_dirty: false,
            shutdown_called: false,
            pending: VecDeque::new(),
            _lib: lib,
        })
    }

    pub fn run_callbacks(&self) {
        // SAFETY: Steamworks session is active on the main thread.
        unsafe { (self.symbols.run_callbacks)() };
    }

    /// Returns `true` once Steam has delivered initial user stats for this app.
    pub fn probe_stats_ready(&self) -> bool {
        let probe = KNOWN_ACHIEVEMENTS[0];
        self.get_achievement(probe).is_some()
    }

    /// Reads the current unlocked achievements and readable stats from Steam.
    pub fn snapshot(&self) -> SteamSnapshot {
        let mut unlocked_set = BTreeSet::new();
        let mut enumerated = false;
        if let (Some(get_num), Some(get_name)) = (
            self.symbols.get_num_achievements,
            self.symbols.get_achievement_name,
        ) {
            // SAFETY: `self.stats_ptr` is a live `ISteamUserStats*`.
            let count = unsafe { get_num(self.stats_ptr) }.min(512);
            if count > 0 {
                enumerated = true;
                for idx in 0..count {
                    // SAFETY: `idx < count` on live `self.stats_ptr`.
                    let raw = unsafe { get_name(self.stats_ptr, idx) };
                    if raw.is_null() {
                        continue;
                    }
                    // SAFETY: Steam returns a static NUL-terminated UTF-8 achievement name.
                    let name = unsafe { CStr::from_ptr(raw) }.to_string_lossy();
                    if self.get_achievement(&name) == Some(true) {
                        unlocked_set.insert(name.into_owned());
                    }
                }
            }
        }
        if !enumerated {
            for &code in KNOWN_ACHIEVEMENTS {
                if self.get_achievement(code) == Some(true) {
                    unlocked_set.insert(code.to_owned());
                }
            }
        }

        let mut stats = Vec::new();
        for &stat in KNOWN_STATS {
            if let Some(val) = self.get_stat_i32(stat) {
                stats.push((stat.to_owned(), val));
            }
        }

        SteamSnapshot {
            unlocked: unlocked_set.into_iter().collect(),
            stats,
        }
    }

    /// Enqueues a protocol command for execution (no-op when `--read-only`).
    pub fn enqueue(&mut self, cmd: BridgeCommand) {
        if self.read_only {
            return;
        }
        let kind = match cmd {
            BridgeCommand::Unlock(code) => PendingOpKind::Unlock(code),
            BridgeCommand::Add { stat, delta } => PendingOpKind::Add { stat, delta },
            BridgeCommand::Raise { stat, value } => PendingOpKind::Raise { stat, value },
            BridgeCommand::Quit => return,
        };
        if self.pending.len() >= MAX_PENDING_OPS {
            return;
        }
        self.pending.push_back(PendingOp {
            kind,
            wait_ticks: 0,
        });
    }

    /// Pumps callbacks, executes pending operations, and flushes `StoreStats` when dirty.
    pub fn tick(&mut self) {
        self.run_callbacks();
        self.process_pending();
    }

    /// Drains any ready operations and flushes `StoreStats` right before `SteamAPI_Shutdown`.
    pub fn flush_before_shutdown(&mut self) {
        self.process_pending();
    }

    fn process_pending(&mut self) {
        if self.read_only {
            self.pending.clear();
            return;
        }
        while let Some(mut op) = self.pending.pop_front() {
            let outcome = match &op.kind {
                PendingOpKind::Unlock(code) => self.try_unlock(code, &mut op.wait_ticks),
                PendingOpKind::Add { stat, delta } => {
                    self.try_stat(stat, *delta, true, &mut op.wait_ticks)
                }
                PendingOpKind::Raise { stat, value } => {
                    self.try_stat(stat, *value, false, &mut op.wait_ticks)
                }
            };
            if matches!(outcome, OpOutcome::Wait) {
                self.pending.push_front(op);
                break;
            }
        }
        if self.stats_dirty {
            // SAFETY: `self.stats_ptr` is active.
            let _ = unsafe { (self.symbols.store_stats)(self.stats_ptr) };
            self.stats_dirty = false;
        }
    }

    fn try_unlock(&mut self, code: &str, wait_ticks: &mut u32) -> OpOutcome {
        if let Some(achieved) = self.get_achievement(code) {
            if !achieved {
                self.set_achievement_now(code);
            }
            return OpOutcome::Done;
        }
        *wait_ticks = wait_ticks.saturating_add(1);
        if *wait_ticks < MAX_WAIT_TICKS {
            return OpOutcome::Wait;
        }
        self.set_achievement_now(code);
        OpOutcome::Done
    }

    fn try_stat(
        &mut self,
        stat: &str,
        operand: i32,
        is_add: bool,
        wait_ticks: &mut u32,
    ) -> OpOutcome {
        let Some(current) = self.get_stat_i32(stat) else {
            *wait_ticks = wait_ticks.saturating_add(1);
            if *wait_ticks < MAX_WAIT_TICKS {
                return OpOutcome::Wait;
            }
            return OpOutcome::Done;
        };
        let next = if is_add {
            current.saturating_add(operand)
        } else {
            operand
        };
        if next != current && (is_add || next > current) && self.set_stat_i32_now(stat, next) {
            self.stats_dirty = true;
        }
        for &(threshold, ach) in stat_thresholds(stat) {
            if next >= threshold {
                let mut done_wait = MAX_WAIT_TICKS;
                let _ = self.try_unlock(ach, &mut done_wait);
            }
        }
        OpOutcome::Done
    }

    fn get_achievement(&self, code: &str) -> Option<bool> {
        let cname = CString::new(code).ok()?;
        let mut achieved = false;
        // SAFETY: `self.stats_ptr` is active, `cname` is NUL-terminated, `achieved` is valid.
        let ok = unsafe {
            (self.symbols.get_achievement)(self.stats_ptr, cname.as_ptr(), &mut achieved)
        };
        ok.then_some(achieved)
    }

    fn set_achievement_now(&mut self, code: &str) {
        if self.read_only {
            return;
        }
        let Ok(cname) = CString::new(code) else {
            return;
        };
        // SAFETY: `self.stats_ptr` is active and `cname` is NUL-terminated.
        if unsafe { (self.symbols.set_achievement)(self.stats_ptr, cname.as_ptr()) } {
            self.stats_dirty = true;
        }
    }

    fn get_stat_i32(&self, stat: &str) -> Option<i32> {
        let cname = CString::new(stat).ok()?;
        let mut value = 0i32;
        // SAFETY: `self.stats_ptr` is active, `cname` is NUL-terminated, `value` is valid.
        let ok = unsafe { (self.symbols.get_stat_i32)(self.stats_ptr, cname.as_ptr(), &mut value) };
        ok.then_some(value)
    }

    fn set_stat_i32_now(&self, stat: &str, value: i32) -> bool {
        if self.read_only {
            return false;
        }
        let Ok(cname) = CString::new(stat) else {
            return false;
        };
        // SAFETY: `self.stats_ptr` is active and `cname` is NUL-terminated.
        unsafe { (self.symbols.set_stat_i32)(self.stats_ptr, cname.as_ptr(), value) }
    }
}

impl Drop for SteamSession {
    fn drop(&mut self) {
        if !self.shutdown_called {
            self.shutdown_called = true;
            // SAFETY: Steamworks was initialized in `SteamSession::open` and `_lib` is still live.
            unsafe { (self.symbols.shutdown)() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct MockSteamState {
        stats_ready: bool,
        stats: BTreeMap<String, i32>,
        unlocked: BTreeSet<String>,
        store_calls: u32,
        callbacks_calls: u32,
        shutdown_calls: u32,
    }

    unsafe extern "C" fn mock_init_bool() -> bool {
        true
    }

    unsafe extern "C" fn mock_noop() {}

    unsafe extern "C" fn mock_user_stats_null() -> *mut ISteamUserStats {
        std::ptr::null_mut()
    }

    unsafe extern "C" fn mock_get_stat(
        ptr: *mut ISteamUserStats,
        name: *const c_char,
        out: *mut i32,
    ) -> bool {
        // SAFETY: Test harness passes `&raw mut MockSteamState` cast to `*mut ISteamUserStats`.
        let state = unsafe { &*(ptr.cast::<MockSteamState>()) };
        if !state.stats_ready {
            return false;
        }
        // SAFETY: `name` is a NUL-terminated CString from `SteamSession`.
        let key = unsafe { CStr::from_ptr(name) }.to_string_lossy();
        let val = state.stats.get(key.as_ref()).copied().unwrap_or(0);
        // SAFETY: `out` is a valid mutable `i32` pointer from `get_stat_i32`.
        unsafe { *out = val };
        true
    }

    unsafe extern "C" fn mock_set_stat(
        ptr: *mut ISteamUserStats,
        name: *const c_char,
        value: i32,
    ) -> bool {
        // SAFETY: Test harness passes `&raw mut MockSteamState` exclusively to `SteamSession`.
        let state = unsafe { &mut *(ptr.cast::<MockSteamState>()) };
        // SAFETY: `name` is a NUL-terminated CString from `SteamSession`.
        let key = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        state.stats.insert(key, value);
        true
    }

    unsafe extern "C" fn mock_get_ach(
        ptr: *mut ISteamUserStats,
        name: *const c_char,
        out: *mut bool,
    ) -> bool {
        // SAFETY: Test harness passes `&raw mut MockSteamState`.
        let state = unsafe { &*(ptr.cast::<MockSteamState>()) };
        if !state.stats_ready {
            return false;
        }
        // SAFETY: `name` is a NUL-terminated CString from `SteamSession`.
        let key = unsafe { CStr::from_ptr(name) }.to_string_lossy();
        let achieved = state.unlocked.contains(key.as_ref());
        // SAFETY: `out` is a valid mutable `bool` pointer from `get_achievement`.
        unsafe { *out = achieved };
        true
    }

    unsafe extern "C" fn mock_set_ach(ptr: *mut ISteamUserStats, name: *const c_char) -> bool {
        // SAFETY: Test harness passes `&raw mut MockSteamState` exclusively to `SteamSession`.
        let state = unsafe { &mut *(ptr.cast::<MockSteamState>()) };
        // SAFETY: `name` is a NUL-terminated CString from `SteamSession`.
        let key = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        state.unlocked.insert(key);
        true
    }

    unsafe extern "C" fn mock_store_stats(ptr: *mut ISteamUserStats) -> bool {
        // SAFETY: Test harness passes `&raw mut MockSteamState` exclusively to `SteamSession`.
        let state = unsafe { &mut *(ptr.cast::<MockSteamState>()) };
        state.store_calls += 1;
        true
    }

    fn make_mock_session(state: &mut MockSteamState, read_only: bool) -> SteamSession {
        let symbols = SteamSymbols {
            init: InitKind::Bool(mock_init_bool),
            shutdown: mock_noop,
            run_callbacks: mock_noop,
            user_stats: mock_user_stats_null,
            request_current_stats: None,
            get_stat_i32: mock_get_stat,
            set_stat_i32: mock_set_stat,
            get_achievement: mock_get_ach,
            set_achievement: mock_set_ach,
            store_stats: mock_store_stats,
            get_num_achievements: None,
            get_achievement_name: None,
        };
        SteamSession {
            symbols,
            stats_ptr: (&raw mut *state).cast::<ISteamUserStats>(),
            read_only,
            stats_dirty: false,
            shutdown_called: false,
            pending: VecDeque::new(),
            _lib: DynamicLibrary::null(),
        }
    }

    #[test]
    fn steam_session_queue_retries_enforces_monotonic_raise_thresholds_and_read_only() {
        // 1. Queued Add + Raise wait while stats_ready == false, then apply & batch StoreStats once.
        let mut mock = MockSteamState {
            stats_ready: false,
            ..Default::default()
        };
        mock.stats.insert("stat_pickups".to_owned(), 9);
        mock.stats.insert("stat_peak_cash".to_owned(), 50_000);
        {
            let mut session = make_mock_session(&mut mock, false);
            session.enqueue(BridgeCommand::Add {
                stat: "stat_pickups".to_owned(),
                delta: 1,
            });
            // Lower Raise must be ignored (monotonic guard).
            session.enqueue(BridgeCommand::Raise {
                stat: "stat_peak_cash".to_owned(),
                value: 25_000,
            });
            session.tick();
            assert_eq!(session.pending.len(), 2, "ops must stay queued until ready");
        }
        assert_eq!(mock.store_calls, 0);

        mock.stats_ready = true;
        {
            let mut session = make_mock_session(&mut mock, false);
            session.enqueue(BridgeCommand::Add {
                stat: "stat_pickups".to_owned(),
                delta: 1,
            });
            session.enqueue(BridgeCommand::Raise {
                stat: "stat_peak_cash".to_owned(),
                value: 25_000,
            });
            session.enqueue(BridgeCommand::Raise {
                stat: "stat_peak_cash".to_owned(),
                value: 75_000,
            });
            session.tick();
            assert!(session.pending.is_empty());
        }
        assert_eq!(mock.stats.get("stat_pickups"), Some(&10));
        assert_eq!(mock.stats.get("stat_peak_cash"), Some(&75_000));
        assert!(mock.unlocked.contains("ACH_PICKUP_FIRST"));
        assert!(mock.unlocked.contains("ACH_PICKUP_10"));
        assert_eq!(mock.store_calls, 1, "batch should flush StoreStats once");

        // 2. Read-only mode drops all mutations and never calls StoreStats.
        let before_store = mock.store_calls;
        {
            let mut ro_session = make_mock_session(&mut mock, true);
            ro_session.enqueue(BridgeCommand::Unlock("ACH_RACE_WON".to_owned()));
            ro_session.enqueue(BridgeCommand::Add {
                stat: "stat_pickups".to_owned(),
                delta: 5,
            });
            ro_session.tick();
            ro_session.flush_before_shutdown();
        }
        assert!(!mock.unlocked.contains("ACH_RACE_WON"));
        assert_eq!(mock.stats.get("stat_pickups"), Some(&10));
        assert_eq!(mock.store_calls, before_store);
        assert_eq!(mock.callbacks_calls, 0);
        assert_eq!(mock.shutdown_calls, 0);
    }
}
