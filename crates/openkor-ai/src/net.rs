//! Deterministic multiplayer station table, load balancing, foreign-flag handling,
//! and AI network message validation matching `src/ai/ai_traffic.cpp`.

use crate::drivers::{PLAYER_FLAG_FOREIGN, PLAYER_FLAG_RACING, PLAYER_KIND_HUMAN};
use crate::host::AiDiagnostic;

/// Retail AI multiplayer protocol version tag (`s_66f62c` in `ai_traffic.cpp`).
pub const NET_PROTOCOL_VERSION: u32 = 0x8234_5638;

/// Inclusive range of AI network message IDs handled by `Ai_NetMessage`.
pub const NET_MSG_MIN: i32 = 991;
pub const NET_MSG_MAX: i32 = 999;
/// Network message: register a newly arrived player (`991`).
pub const NET_MSG_NEW_PLAYER: i32 = 991;
/// Network message: reload an existing player's state (`992`).
pub const NET_MSG_PLAYER_STATE: i32 = 992;
/// Network message: announce host station ID (`994`).
pub const NET_MSG_SET_HOST: i32 = 994;

/// One multiplayer machine entry matching `AiNetMachine` (`ai.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NetMachine {
    pub is_host: bool,
    pub is_local: bool,
    pub load: i32,
    pub id: u32,
}

/// Station assignment result produced by [`NetMachineTable::assign_player_station`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StationAssignment {
    pub station_id: u32,
    pub flags: u32,
    pub machine_index: usize,
}

/// Classification of an incoming `Ai_NetMessage` ID (`991..=999`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetMessageKind {
    NewPlayer,
    PlayerState,
    SetHost,
    Reserved(i32),
}

/// Structured retail diagnostics emitted by `Ai_NetMessage` (`Pm_Report` in `ai_traffic.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetDiagnostic {
    /// AI subsystem not initialized before network message arrived (`code=1, line=103`).
    SubsystemNotInitialized,
    /// Host received a `994` server claim from another station (`code=1, line=110`).
    AnotherServerClaim,
    /// Message `994` referenced an unknown station ID (`code=1, line=116`).
    ServerNotFound,
    /// Message `991` carried a version != [`NET_PROTOCOL_VERSION`] (`code=100, line=130`).
    IncompatibleVersion,
    /// Message `991` named a player that already exists (`code=1, line=137`).
    PlayerAlreadyExists,
    /// Message `992` named a player that does not exist (`code=1, line=162`).
    PlayerNotFound,
}

impl NetDiagnostic {
    /// Converts this diagnostic into the retail [`AiDiagnostic`] tuple `(kind=0, code, line, msg)`.
    #[must_use]
    pub fn to_ai_diagnostic(self, arg_a: &str) -> AiDiagnostic {
        match self {
            Self::SubsystemNotInitialized => {
                AiDiagnostic::new(0, 1, 103, "AI Subsystem has not been initialized", "", "")
            }
            Self::AnotherServerClaim => {
                AiDiagnostic::new(0, 1, 110, "Another station claims to be the server", "", "")
            }
            Self::ServerNotFound => AiDiagnostic::new(
                0,
                1,
                116,
                "Can not find server with the given identifier",
                "",
                "",
            ),
            Self::IncompatibleVersion => AiDiagnostic::new(
                0,
                100,
                130,
                "Some of the machines in the multiplayer game runs an older, incompatible version of the program",
                "",
                "",
            ),
            Self::PlayerAlreadyExists => {
                AiDiagnostic::new(0, 1, 137, "Player already exist", arg_a, "")
            }
            Self::PlayerNotFound => {
                AiDiagnostic::new(0, 1, 162, "Can not find player with the name", arg_a, "")
            }
        }
    }
}

/// Pure-Rust model of the multiplayer station list (`s_vec68d308` / `s_pm68d314` / `s_68d318` / `s_68d320`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NetMachineTable {
    machines: Vec<NetMachine>,
    local_index: Option<usize>,
    host_index: Option<usize>,
}

impl NetMachineTable {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            machines: Vec::new(),
            local_index: None,
            host_index: None,
        }
    }

    #[must_use]
    #[inline]
    pub fn machines(&self) -> &[NetMachine] {
        &self.machines
    }

    #[must_use]
    #[inline]
    pub fn local_index(&self) -> Option<usize> {
        self.local_index
    }

    #[must_use]
    #[inline]
    pub fn host_index(&self) -> Option<usize> {
        self.host_index
    }

    /// Returns the local station's `id`, or `None` if the table has not been built.
    #[must_use]
    #[inline]
    pub fn local_station_id(&self) -> Option<u32> {
        self.local_index
            .and_then(|idx| self.machines.get(idx))
            .map(|m| m.id)
    }

    /// Clears all stations and resets local/host indices.
    pub fn clear(&mut self) {
        self.machines.clear();
        self.local_index = None;
        self.host_index = None;
    }

    /// Returns the local machine slot when `mult_on`, or `0` when offline (`Mult_46e120`).
    #[must_use]
    #[inline]
    pub fn mult_local_index(&self, mult_on: bool) -> usize {
        if mult_on {
            self.local_index.unwrap_or(0)
        } else {
            0
        }
    }

    /// Returns the machine count when `mult_on`, or `1` when offline (`Mult_PlayerCount`).
    #[must_use]
    #[inline]
    pub fn mult_player_count(&self, mult_on: bool) -> usize {
        if mult_on { self.machines.len() } else { 1 }
    }

    /// Rebuilds the station table from `remote_ids` plus `local_id`, stably sorted by unsigned
    /// `u32` `id` ascending (`Net_ListMachines`).
    ///
    /// When `local_is_host` is true, marks the local entry as host and returns `Some(local_id)`
    /// for the message `994` announcement payload.
    pub fn rebuild(
        &mut self,
        remote_ids: &[u32],
        local_id: u32,
        local_is_host: bool,
    ) -> Option<u32> {
        self.clear();
        self.machines
            .reserve(remote_ids.len().saturating_add(1).max(8));
        for &id in remote_ids {
            self.machines.push(NetMachine {
                is_host: false,
                is_local: false,
                load: 0,
                id,
            });
        }
        self.machines.push(NetMachine {
            is_host: false,
            is_local: true,
            load: 0,
            id: local_id,
        });
        // Unsigned u32 ascending stable sort matching Rec12_StableSort (`jae`/`jb`).
        self.machines.sort_by_key(|m| m.id);
        let local_idx = self.machines.iter().position(|m| m.is_local)?;
        self.local_index = Some(local_idx);
        if local_is_host {
            self.machines[local_idx].is_host = true;
            self.host_index = Some(local_idx);
            Some(self.machines[local_idx].id)
        } else {
            None
        }
    }

    /// Selects the host station for message `994` (`Ai_NetMessage` case 994).
    ///
    /// Emits [`NetDiagnostic::AnotherServerClaim`] (line 110) if `already_host` is true, then
    /// searches for `server_id`. Fails closed by emitting [`NetDiagnostic::ServerNotFound`]
    /// (line 116) and returning `None` without mutating state if absent. On hit, sets `is_host`
    /// on the matched entry while retaining any prior `is_host` bits verbatim.
    pub fn select_host_by_id(
        &mut self,
        server_id: u32,
        already_host: bool,
        mut on_diag: impl FnMut(NetDiagnostic),
    ) -> Option<usize> {
        if already_host {
            on_diag(NetDiagnostic::AnotherServerClaim);
        }
        let Some(idx) = self.machines.iter().position(|m| m.id == server_id) else {
            on_diag(NetDiagnostic::ServerNotFound);
            return None;
        };
        self.machines[idx].is_host = true;
        self.host_index = Some(idx);
        Some(idx)
    }

    /// Assigns a station for a newly created player (`Net_SendPlayer`).
    ///
    /// Returns `None` if no local machine exists in the table. Human players (`kind == 1`) receive
    /// the local station without incrementing load or modifying flags; AI players select the
    /// earliest station with minimum signed `load`, increment its load, and OR `0x100`
    /// (`PLAYER_FLAG_FOREIGN`) only when `best.id != local.id`.
    pub fn assign_player_station(
        &mut self,
        player_kind: i32,
        current_flags: u32,
    ) -> Option<StationAssignment> {
        let local_idx = self.local_index?;
        let local_id = self.machines.get(local_idx)?.id;
        if player_kind == PLAYER_KIND_HUMAN {
            return Some(StationAssignment {
                station_id: local_id,
                flags: current_flags,
                machine_index: local_idx,
            });
        }
        let mut best_idx = 0usize;
        for idx in 1..self.machines.len() {
            if self.machines[idx].load < self.machines[best_idx].load {
                best_idx = idx;
            }
        }
        let best = &mut self.machines[best_idx];
        best.load = best.load.wrapping_add(1);
        let station_id = best.id;
        let flags = if station_id != local_id {
            current_flags | PLAYER_FLAG_FOREIGN
        } else {
            current_flags
        };
        Some(StationAssignment {
            station_id,
            flags,
            machine_index: best_idx,
        })
    }
}

/// Sets or clears bit `0x100` (`PLAYER_FLAG_FOREIGN`) based on station ownership (`Pm_SetForeign`).
#[must_use]
#[inline]
pub const fn apply_foreign_flag(flags: u32, station_id: u32, local_station_id: u32) -> u32 {
    if station_id != local_station_id {
        flags | PLAYER_FLAG_FOREIGN
    } else {
        flags & !PLAYER_FLAG_FOREIGN
    }
}

/// Classifies an incoming network message ID (`Ai_NetMessage`: handles `991..=999` only).
#[must_use]
#[inline]
pub const fn classify_net_message(id: i32) -> Option<NetMessageKind> {
    match id {
        NET_MSG_NEW_PLAYER => Some(NetMessageKind::NewPlayer),
        NET_MSG_PLAYER_STATE => Some(NetMessageKind::PlayerState),
        NET_MSG_SET_HOST => Some(NetMessageKind::SetHost),
        993 | 995..=NET_MSG_MAX => Some(NetMessageKind::Reserved(id)),
        _ => None,
    }
}

/// Returns `true` iff `version` matches retail [`NET_PROTOCOL_VERSION`] (`0x8234_5638`).
#[must_use]
#[inline]
pub const fn is_compatible_net_version(version: u32) -> bool {
    version == NET_PROTOCOL_VERSION
}

/// Returns `true` iff a `992` player-state sync clears `PLAYER_FLAG_RACING` (`0x4000`: `1 -> 0`).
#[must_use]
#[inline]
pub const fn should_finish_racing_on_sync(existing_flags: u32, incoming_flags: u32) -> bool {
    (existing_flags & PLAYER_FLAG_RACING) != 0 && (incoming_flags & PLAYER_FLAG_RACING) == 0
}

/// Returns `true` iff a newly joined `991` player must immediately retire (`game_phase` `1` or `2`).
#[must_use]
#[inline]
pub const fn should_retire_on_join(game_phase: i32) -> bool {
    matches!(game_phase, 1 | 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebuild_sorts_unsigned_handles_duplicate_local_and_counts() {
        let mut table = NetMachineTable::new();
        assert_eq!(table.local_station_id(), None);
        assert_eq!(table.mult_local_index(false), 0);
        assert_eq!(table.mult_local_index(true), 0);
        assert_eq!(table.mult_player_count(false), 1);
        assert_eq!(table.mult_player_count(true), 0);

        // High-bit u32 ID (0x8000_0001) must sort AFTER 100 (unsigned u32 order, not signed i32!).
        let announce = table.rebuild(&[0x8000_0001, 50, 100], 75, true);
        assert_eq!(announce, Some(75));
        assert_eq!(
            table.machines().iter().map(|m| m.id).collect::<Vec<_>>(),
            vec![50, 75, 100, 0x8000_0001]
        );
        assert_eq!(table.local_index(), Some(1));
        assert_eq!(table.host_index(), Some(1));
        assert_eq!(table.local_station_id(), Some(75));
        assert!(table.machines()[1].is_local && table.machines()[1].is_host);
        assert_eq!(table.mult_local_index(false), 0);
        assert_eq!(table.mult_local_index(true), 1);
        assert_eq!(table.mult_player_count(false), 1);
        assert_eq!(table.mult_player_count(true), 4);

        // Repeated rebuild clears prior machines and host_index when rebuilding as non-host.
        assert_eq!(table.rebuild(&[300], 200, false), None);
        assert_eq!(
            table.machines().iter().map(|m| m.id).collect::<Vec<_>>(),
            vec![200, 300]
        );
        assert_eq!(table.local_index(), Some(0));
        assert_eq!(table.host_index(), None);
        assert!(!table.machines()[0].is_host && !table.machines()[1].is_host);

        // clear() resets all state; select_host_by_id fails closed on empty table.
        table.clear();
        assert!(table.machines().is_empty());
        assert_eq!(table.local_index(), None);
        assert_eq!(table.host_index(), None);
        assert_eq!(table.local_station_id(), None);
        let mut empty_diags = Vec::new();
        assert_eq!(
            table.select_host_by_id(200, false, |d| empty_diags.push(d)),
            None
        );
        assert_eq!(empty_diags, vec![NetDiagnostic::ServerNotFound]);

        // Duplicate local_id in remotes: stable sort keeps remote before local, local_index picks is_local == true.
        let mut dup = NetMachineTable::new();
        assert_eq!(dup.rebuild(&[20, 10], 20, false), None);
        assert_eq!(dup.machines().len(), 3);
        assert_eq!(
            dup.machines()[1],
            NetMachine {
                is_host: false,
                is_local: false,
                load: 0,
                id: 20
            }
        );
        assert_eq!(
            dup.machines()[2],
            NetMachine {
                is_host: false,
                is_local: true,
                load: 0,
                id: 20
            }
        );
        assert_eq!(dup.local_index(), Some(2));
        assert_eq!(dup.host_index(), None);

        // select_host_by_id matches the FIRST entry with id == 20 (index 1, matching).
        let mut diags = Vec::new();
        assert_eq!(dup.select_host_by_id(20, false, |d| diags.push(d)), Some(1));
        assert!(diags.is_empty());
        assert!(dup.machines()[1].is_host);

        // assign_player_station compares best.id != local_id (NOT index), so id=20 at index 1 stays non-foreign!
        dup.machines[0].load = 5;
        let a = dup.assign_player_station(2, 0).unwrap();
        assert_eq!(a.machine_index, 1);
        assert_eq!(a.station_id, 20);
        assert_eq!(a.flags & PLAYER_FLAG_FOREIGN, 0);
    }

    #[test]
    fn assign_station_balances_signed_loads_and_preserves_human_flags() {
        let mut empty = NetMachineTable::new();
        assert_eq!(empty.assign_player_station(1, 0), None);
        assert_eq!(empty.assign_player_station(2, 0), None);

        let mut table = NetMachineTable::new();
        table.rebuild(&[10, 30], 20, false);

        // Human player gets local_id (20), does not increment load or alter flags.
        let h = table
            .assign_player_station(PLAYER_KIND_HUMAN, 0x105)
            .unwrap();
        assert_eq!(
            h,
            StationAssignment {
                station_id: 20,
                flags: 0x105,
                machine_index: 1,
            }
        );
        assert_eq!(
            table.machines().iter().map(|m| m.load).collect::<Vec<_>>(),
            vec![0, 0, 0]
        );

        // Tied loads -> picks earliest index (0 -> id 10 != local 20 -> sets 0x100).
        let a1 = table.assign_player_station(2, 0x4).unwrap();
        assert_eq!(a1.machine_index, 0);
        assert_eq!(a1.station_id, 10);
        assert_eq!(a1.flags, 0x4 | PLAYER_FLAG_FOREIGN);

        // Next pick -> index 1 (id 20 == local 20 -> does NOT clear pre-existing 0x100!).
        let a2 = table
            .assign_player_station(2, PLAYER_FLAG_FOREIGN | 0x8)
            .unwrap();
        assert_eq!(a2.machine_index, 1);
        assert_eq!(a2.station_id, 20);
        assert_eq!(a2.flags, PLAYER_FLAG_FOREIGN | 0x8);

        // Negative signed load wins over 0 (signed i32 `<` comparison).
        table.machines[2].load = -2;
        let a3 = table.assign_player_station(3, 0).unwrap();
        assert_eq!(a3.machine_index, 2);
        assert_eq!(a3.station_id, 30);
        assert_eq!(table.machines[2].load, -1);
        assert_eq!(a3.flags, PLAYER_FLAG_FOREIGN);
    }

    #[test]
    fn select_host_dual_diagnostics_prior_host_retention_and_message_helpers() {
        let mut table = NetMachineTable::new();
        table.rebuild(&[10, 30], 20, true);
        assert!(table.machines()[1].is_host);

        // Dual diagnostics: already_host + missing server_id emits 110 then 116 and fails closed.
        let mut diags = Vec::new();
        assert_eq!(table.select_host_by_id(999, true, |d| diags.push(d)), None);
        assert_eq!(
            diags,
            vec![
                NetDiagnostic::AnotherServerClaim,
                NetDiagnostic::ServerNotFound
            ]
        );
        assert_eq!(table.host_index(), Some(1));
        assert!(!table.machines()[0].is_host && table.machines()[1].is_host);

        // Valid server_id sets new is_host while retaining prior is_host flag verbatim.
        diags.clear();
        assert_eq!(
            table.select_host_by_id(30, false, |d| diags.push(d)),
            Some(2)
        );
        assert!(diags.is_empty());
        assert_eq!(table.host_index(), Some(2));
        assert!(table.machines()[1].is_host && table.machines()[2].is_host);

        // apply_foreign_flag sets and clears 0x100.
        assert_eq!(apply_foreign_flag(0x10, 30, 20), 0x10 | PLAYER_FLAG_FOREIGN);
        assert_eq!(apply_foreign_flag(0x10 | PLAYER_FLAG_FOREIGN, 20, 20), 0x10);

        // classify_net_message across 990..=1000.
        assert_eq!(classify_net_message(990), None);
        assert_eq!(classify_net_message(991), Some(NetMessageKind::NewPlayer));
        assert_eq!(classify_net_message(992), Some(NetMessageKind::PlayerState));
        assert_eq!(
            classify_net_message(993),
            Some(NetMessageKind::Reserved(993))
        );
        assert_eq!(classify_net_message(994), Some(NetMessageKind::SetHost));
        for id in 995..=999 {
            assert_eq!(classify_net_message(id), Some(NetMessageKind::Reserved(id)));
        }
        assert_eq!(classify_net_message(1000), None);

        // Version, racing transition (1 -> 0 only), and retire phase checks.
        assert!(is_compatible_net_version(NET_PROTOCOL_VERSION));
        assert!(!is_compatible_net_version(NET_PROTOCOL_VERSION - 1));

        assert!(!should_finish_racing_on_sync(0, 0));
        assert!(!should_finish_racing_on_sync(0, PLAYER_FLAG_RACING));
        assert!(should_finish_racing_on_sync(PLAYER_FLAG_RACING, 0));
        assert!(!should_finish_racing_on_sync(
            PLAYER_FLAG_RACING,
            PLAYER_FLAG_RACING
        ));

        assert!(!should_retire_on_join(0));
        assert!(should_retire_on_join(1));
        assert!(should_retire_on_join(2));
        assert!(!should_retire_on_join(3));

        // All 6 NetDiagnostic retail tuples.
        let d103 = NetDiagnostic::SubsystemNotInitialized.to_ai_diagnostic("");
        assert_eq!((d103.kind, d103.code, d103.line), (0, 1, 103));
        let d110 = NetDiagnostic::AnotherServerClaim.to_ai_diagnostic("");
        assert_eq!((d110.kind, d110.code, d110.line), (0, 1, 110));
        let d116 = NetDiagnostic::ServerNotFound.to_ai_diagnostic("");
        assert_eq!((d116.kind, d116.code, d116.line), (0, 1, 116));
        let d130 = NetDiagnostic::IncompatibleVersion.to_ai_diagnostic("");
        assert_eq!((d130.kind, d130.code, d130.line), (0, 100, 130));
        let d137 = NetDiagnostic::PlayerAlreadyExists.to_ai_diagnostic("Driver1");
        assert_eq!(
            (d137.kind, d137.code, d137.line, d137.arg_a.as_str()),
            (0, 1, 137, "Driver1")
        );
        let d162 = NetDiagnostic::PlayerNotFound.to_ai_diagnostic("Ghost");
        assert_eq!(
            (d162.kind, d162.code, d162.line, d162.arg_a.as_str()),
            (0, 1, 162, "Ghost")
        );
    }
}
