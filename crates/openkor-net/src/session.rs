//! King of the Road: Enhanced lobby session (`NetSession`) and player table (`MpPlayersData`).
//!
//! Mirrors the ENet lobby/session wire protocol and `MpPlayersData.{h,cpp}`:
//! up to 8 players, 15-byte CP1251 nicknames, duplicate-nick rejection (`0xFF`),
//! idempotent applicant caching for repeated `902` join requests, 1-second client retry,
//! `950` race setup exchange, and configurable world-state send cadence (default `30 Hz`).

use std::collections::BTreeMap;

use crate::inet_message::InetMessage;
use crate::records::{
    JoinAnswer, JoinRequest, MAX_LOBBY_PLAYERS, MAX_NICK_BYTES, MSG_JOIN_ANSWER, MSG_JOIN_REQUEST,
    MSG_RACE_SETUP, NO_LOBBY_SLOT, RaceSetupRecord,
};
use crate::transport::{
    ALL_PLAYERS, DEFAULT_PORT, HOST_PLAYER_ID, JoinResult, SessionTransport, TransportEvent,
};

pub const DEFAULT_SEND_RATE_HZ: u32 = 30;
pub const JOIN_REQUEST_RETRY_MS: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionMode {
    Lan = 0,
    Address = 1,
}

impl ConnectionMode {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Lan => "Local network",
            Self::Address => "IP address",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionRole {
    None = 0,
    Client = 1,
    Host = 2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostSettingsPoll {
    Pending,
    Received(RaceSetupRecord),
    HostDisconnected,
}

/// Lobby player table matching `MpPlayersData` (`0x6CEA10`, max 8 sparse slots).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MpPlayersData {
    slots: [Option<Vec<u8>>; MAX_LOBBY_PLAYERS],
    loaded_flags: [bool; MAX_LOBBY_PLAYERS],
}

impl MpPlayersData {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.slots = Default::default();
        self.loaded_flags = [false; MAX_LOBBY_PLAYERS];
    }

    /// Number of currently occupied lobby slots.
    pub fn count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Dense slot span (`highest_occupied_slot + 1`, or `0` if empty) so wire indices stay aligned.
    pub fn slot_span(&self) -> usize {
        self.slots
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |idx| idx + 1)
    }

    /// Returns slot-aligned nicknames (`0..slot_span`), with empty `Vec` for vacant middle slots.
    pub fn nicknames(&self) -> Vec<Vec<u8>> {
        self.slots[..self.slot_span()]
            .iter()
            .map(|slot| slot.clone().unwrap_or_default())
            .collect()
    }

    /// Returns only currently occupied lobby nicknames (for UI lobby lists).
    pub fn active_nicknames(&self) -> Vec<&[u8]> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_deref())
            .collect()
    }

    pub fn nickname(&self, slot: usize) -> Option<&[u8]> {
        self.slots.get(slot).and_then(|s| s.as_deref())
    }

    pub fn is_loaded(&self, slot: usize) -> bool {
        self.loaded_flags.get(slot).copied().unwrap_or(false)
    }

    pub fn set_loaded(&mut self, slot: usize, loaded: bool) {
        if let Some(flag) = self.loaded_flags.get_mut(slot) {
            *flag = loaded;
        }
    }

    pub fn get_player_id_by_name(&self, name: &[u8]) -> Option<usize> {
        let norm = normalize_nick(name);
        self.slots
            .iter()
            .position(|slot| slot.as_deref() == Some(norm))
    }

    /// Adds a player nickname (truncated to 15 bytes) into the lowest free slot `0..8`,
    /// or `None` (`NO_LOBBY_SLOT = 0xFF` on the wire) if full or nickname already exists.
    pub fn try_add_player(&mut self, name: &[u8]) -> Option<u8> {
        let norm = normalize_nick(name);
        if self.slots.iter().any(|slot| slot.as_deref() == Some(norm)) {
            return None;
        }
        let slot = self.slots.iter().position(Option::is_none)?;
        self.slots[slot] = Some(norm.to_vec());
        Some(slot as u8)
    }

    /// Releases an occupied lobby slot (preserving all other clients' assigned slot indices).
    pub fn remove_slot(&mut self, slot: usize) -> bool {
        if let Some(entry) = self.slots.get_mut(slot)
            && entry.is_some()
        {
            *entry = None;
            self.loaded_flags[slot] = false;
            return true;
        }
        false
    }

    /// Populates sparse slots directly from a received `RaceSetupRecord` nickname table.
    pub fn set_from_race_setup(&mut self, nicknames: &[Vec<u8>]) {
        self.clear();
        for (slot, raw) in nicknames.iter().take(MAX_LOBBY_PLAYERS).enumerate() {
            let norm = normalize_nick(raw);
            if !norm.is_empty() {
                self.slots[slot] = Some(norm.to_vec());
            }
        }
    }
}

fn normalize_nick(raw: &[u8]) -> &[u8] {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    &raw[..end.min(MAX_NICK_BYTES)]
}

fn normalize_host_nick(raw: &[u8]) -> &[u8] {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    &raw[..end.min(JoinAnswer::MAX_HOST_NICK_BYTES - 1)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Applicant {
    player_id: u32,
    player_index: u8,
    lobby_slot: u8,
}

/// Lobby and session state machine mirroring the ENet lobby/session wire protocol.
#[derive(Debug, Clone)]
pub struct NetSession {
    pub is_on: bool,
    pub role: SessionRole,
    pub connection_mode: ConnectionMode,
    pub port: u16,
    pub current_player: u32,
    pub host_player: u32,
    pub local_player_index: u8,
    pub lobby_slot: u8,
    pub players_count: u8,
    pub send_interval_ms: f64,
    pub host_nickname: Vec<u8>,
    pub players: MpPlayersData,
    applicants: Vec<Applicant>,
    last_request_ms: Option<f64>,
}

impl Default for NetSession {
    fn default() -> Self {
        Self::new()
    }
}

impl NetSession {
    pub fn new() -> Self {
        Self {
            is_on: false,
            role: SessionRole::None,
            connection_mode: ConnectionMode::Lan,
            port: DEFAULT_PORT,
            current_player: 0,
            host_player: 0,
            local_player_index: 0,
            lobby_slot: 0,
            players_count: 1,
            send_interval_ms: 1000.0 / f64::from(DEFAULT_SEND_RATE_HZ),
            host_nickname: Vec::new(),
            players: MpPlayersData::new(),
            applicants: Vec::new(),
            last_request_ms: None,
        }
    }

    pub fn uses_address(&self) -> bool {
        self.connection_mode == ConnectionMode::Address
    }

    pub fn set_send_rate_hz(&mut self, send_rate_hz: u32) {
        self.send_interval_ms = if send_rate_hz == 0 {
            0.0
        } else {
            1000.0 / f64::from(send_rate_hz)
        };
    }

    /// Initializes the session and configures the underlying transport (`NetSession::Init`).
    pub fn init(
        &mut self,
        transport: &mut dyn SessionTransport,
        port: u16,
        address: &str,
        send_rate_hz: u32,
    ) {
        if self.is_on {
            return;
        }
        self.port = port;
        self.local_player_index = 0;
        self.lobby_slot = 0;
        self.players_count = 1;
        self.host_player = 0;
        self.current_player = 0;
        self.host_nickname.clear();
        self.players.clear();
        self.applicants.clear();
        self.last_request_ms = None;
        self.set_send_rate_hz(send_rate_hz);
        transport.configure(port, address);
        self.is_on = true;
        log::info!("NetSession: init port={port} address=\"{address}\"");
    }

    /// Tears down the session and closes the transport (`NetSession::Destroy`).
    pub fn destroy(&mut self, transport: &mut dyn SessionTransport) {
        if !self.is_on {
            return;
        }
        transport.close();
        log::info!("NetSession: closed (role={:?})", self.role);
        self.is_on = false;
        self.role = SessionRole::None;
    }

    /// Starts hosting and registers the host nickname as slot `0` (marked loaded).
    pub fn init_as_host(&mut self, transport: &mut dyn SessionTransport, host_nick: &[u8]) -> bool {
        if !self.is_on || self.role != SessionRole::None {
            return false;
        }
        if transport.host(MAX_LOBBY_PLAYERS) != JoinResult::Ready {
            return false;
        }
        self.role = SessionRole::Host;
        self.players.clear();
        if let Some(slot) = self.players.try_add_player(host_nick) {
            self.players.set_loaded(usize::from(slot), true);
        }
        log::info!(
            "NetSession: hosting local_player={}",
            transport.local_player_id()
        );
        true
    }

    /// Advances client connection and `902`/`901` lobby handshake.
    /// If the host rejects with `NO_LOBBY_SLOT (0xFF)` or transport fails, closes the session
    /// (`self.is_on == false`).
    pub fn poll_init_as_client(
        &mut self,
        transport: &mut dyn SessionTransport,
        nickname: &[u8],
        now_ms: f64,
    ) {
        if !self.is_on || self.role != SessionRole::None {
            return;
        }
        match transport.join() {
            JoinResult::Failed => {
                self.destroy(transport);
                return;
            }
            JoinResult::NotFound => return,
            JoinResult::Ready => {}
        }

        let should_send = match self.last_request_ms {
            None => true,
            Some(last) => now_ms > last + JOIN_REQUEST_RETRY_MS,
        };
        if should_send {
            self.last_request_ms = Some(now_ms);
            let req = JoinRequest {
                nickname: normalize_nick(nickname).to_vec(),
            }
            .encode();
            let mut msg = InetMessage::new();
            if msg.add_data_block(MSG_JOIN_REQUEST, &req).is_ok() {
                transport.send(ALL_PLAYERS, msg.as_bytes());
            }
        }

        while let Some(ev) = transport.receive() {
            let TransportEvent::GamePacket { from, data } = ev else {
                continue;
            };
            let Ok(msg) = InetMessage::from_bytes(&data) else {
                continue;
            };
            let Some(raw_ans) = msg.find_data_block(MSG_JOIN_ANSWER) else {
                continue;
            };
            let Ok(ans) = JoinAnswer::decode(raw_ans) else {
                continue;
            };
            if ans.is_rejected() {
                self.destroy(transport);
                return;
            }
            self.local_player_index = ans.player_index;
            self.lobby_slot = ans.lobby_slot;
            self.host_player = from;
            self.host_nickname = ans.host_nickname;
            self.role = SessionRole::Client;
            log::info!(
                "NetSession: accepted by host={} index={} slot={} local_player={}",
                self.host_player,
                self.local_player_index,
                self.lobby_slot,
                transport.local_player_id()
            );
            return;
        }
    }

    /// Host lobby poll: processes incoming `902` join requests and sends `901` answers.
    pub fn await_players(&mut self, transport: &mut dyn SessionTransport, host_nick: &[u8]) {
        if !self.is_on || self.role != SessionRole::Host {
            return;
        }
        while self.is_on {
            let Some(ev) = transport.receive() else {
                break;
            };
            match ev {
                TransportEvent::PlayerLeft { player_id } => {
                    if let Some(pos) = self
                        .applicants
                        .iter()
                        .position(|a| a.player_id == player_id)
                    {
                        let removed = self.applicants.remove(pos);
                        if removed.lobby_slot != NO_LOBBY_SLOT && removed.lobby_slot > 0 {
                            self.players.remove_slot(usize::from(removed.lobby_slot));
                            self.players_count = (self.players.slot_span().max(1)) as u8;
                        }
                    }
                }
                TransportEvent::GamePacket { from, data } => {
                    self.current_player = from;
                    let Ok(msg) = InetMessage::from_bytes(&data) else {
                        continue;
                    };
                    let Some(raw_req) = msg.find_data_block(MSG_JOIN_REQUEST) else {
                        continue;
                    };
                    let Ok(req) = JoinRequest::decode(raw_req) else {
                        continue;
                    };
                    self.answer_join_request(transport, from, &req.nickname, host_nick);
                }
                TransportEvent::PlayerJoined { .. } => {}
            }
        }
    }

    fn answer_join_request(
        &mut self,
        transport: &mut dyn SessionTransport,
        client_id: u32,
        client_nick: &[u8],
        host_nick: &[u8],
    ) {
        if self.role != SessionRole::Host {
            return;
        }
        let host_nick = normalize_host_nick(host_nick);
        let applicant = match self.applicants.iter().find(|a| a.player_id == client_id) {
            Some(&known) => known,
            None => {
                let slot = self
                    .players
                    .try_add_player(client_nick)
                    .unwrap_or(NO_LOBBY_SLOT);
                let index = if slot != NO_LOBBY_SLOT {
                    self.players_count = (self.players.slot_span().max(1)) as u8;
                    slot
                } else {
                    self.players_count
                };
                let added = Applicant {
                    player_id: client_id,
                    player_index: index,
                    lobby_slot: slot,
                };
                self.applicants.push(added);
                added
            }
        };

        let answer = JoinAnswer {
            player_index: applicant.player_index,
            lobby_slot: applicant.lobby_slot,
            host_nickname: host_nick.to_vec(),
        };
        let Ok(payload) = answer.encode() else {
            return;
        };
        let mut msg = InetMessage::new();
        if msg.add_data_block(MSG_JOIN_ANSWER, &payload).is_ok() {
            transport.send(client_id, msg.as_bytes());
        }
    }

    /// Exports transport `player_id -> lobby_slot` for the host and every accepted applicant.
    pub fn peer_lobby_slots(&self) -> BTreeMap<u32, u8> {
        let mut out = BTreeMap::new();
        if self.role == SessionRole::Host {
            out.insert(HOST_PLAYER_ID, 0);
            for a in &self.applicants {
                if a.lobby_slot != NO_LOBBY_SLOT {
                    out.insert(a.player_id, a.lobby_slot);
                }
            }
        }
        out
    }

    /// Host broadcasts `950` `RaceSetupRecord` to all clients (`MenuNode::kBtnStartGame`).
    pub fn broadcast_race_setup(
        &self,
        transport: &mut dyn SessionTransport,
        race_type: u8,
        traffic_size: u8,
        weather: u8,
        day_size: u8,
    ) -> RaceSetupRecord {
        let setup = RaceSetupRecord {
            race_type,
            traffic_size,
            weather,
            day_size,
            players_count: (self.players.slot_span().max(1)) as u8,
            nicknames: self.players.nicknames(),
        };
        let bytes = setup.encode();
        let mut msg = InetMessage::new();
        if msg.add_data_block(MSG_RACE_SETUP, &bytes).is_ok() {
            transport.send(ALL_PLAYERS, msg.as_bytes());
        }
        setup
    }

    /// Client polls for host's `950` `RaceSetupRecord` (`NetSession::ReceiveHostSettings`).
    /// Drains unrelated queued events in one call while returning immediately on `Received`
    /// or `HostDisconnected`.
    pub fn receive_host_settings(
        &mut self,
        transport: &mut dyn SessionTransport,
    ) -> HostSettingsPoll {
        while let Some(ev) = transport.receive() {
            match ev {
                TransportEvent::PlayerLeft { player_id } if player_id == self.host_player => {
                    return HostSettingsPoll::HostDisconnected;
                }
                TransportEvent::GamePacket { from, data } if from == self.host_player => {
                    let Ok(msg) = InetMessage::from_bytes(&data) else {
                        continue;
                    };
                    let Some(raw) = msg.find_data_block(MSG_RACE_SETUP) else {
                        continue;
                    };
                    let Ok(setup) = RaceSetupRecord::decode(raw) else {
                        continue;
                    };
                    self.players_count = setup.players_count;
                    self.players.set_from_race_setup(&setup.nicknames);
                    return HostSettingsPoll::Received(setup);
                }
                _ => {}
            }
        }
        HostSettingsPoll::Pending
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enet::mock::{MockBusState, MockSocket};
    use crate::transport::TransportCore;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct MockSessionTransport {
        core: Option<TransportCore<MockSocket>>,
        bus: Rc<RefCell<MockBusState>>,
        game_port: u16,
        seed: u32,
        now_ms: Rc<RefCell<u32>>,
        port: u16,
        address: String,
    }

    impl MockSessionTransport {
        fn new(
            bus: &Rc<RefCell<MockBusState>>,
            now_ms: &Rc<RefCell<u32>>,
            game_port: u16,
            seed: u32,
        ) -> Self {
            Self {
                core: None,
                bus: Rc::clone(bus),
                game_port,
                seed,
                now_ms: Rc::clone(now_ms),
                port: DEFAULT_PORT,
                address: String::new(),
            }
        }

        fn service(&mut self) {
            let now = *self.now_ms.borrow();
            if let Some(c) = self.core.as_mut() {
                c.service(now);
            }
        }
    }

    impl SessionTransport for MockSessionTransport {
        fn configure(&mut self, port: u16, address: &str) {
            self.port = port;
            self.address = address.to_string();
        }

        fn host(&mut self, max_players: usize) -> JoinResult {
            let sock = MockSocket::bind(&self.bus, self.port);
            self.core = Some(TransportCore::new_host(
                sock,
                None,
                self.port,
                max_players,
                self.seed,
            ));
            JoinResult::Ready
        }

        fn join(&mut self) -> JoinResult {
            if let Some(c) = self.core.as_ref() {
                return if c.is_joined() {
                    JoinResult::Ready
                } else {
                    JoinResult::NotFound
                };
            }
            let sock = MockSocket::bind(&self.bus, self.game_port);
            self.core = Some(TransportCore::new_client(
                sock,
                None,
                self.port,
                &self.address,
                self.seed,
            ));
            JoinResult::NotFound
        }

        fn close(&mut self) {
            self.core = None;
        }

        fn local_player_id(&self) -> u32 {
            self.core.as_ref().map(|c| c.local_player_id()).unwrap_or(0)
        }

        fn remote_players(&self) -> Vec<u32> {
            self.core
                .as_ref()
                .map(|c| c.remote_players())
                .unwrap_or_default()
        }

        fn send(&mut self, player: u32, data: &[u8]) {
            let now = *self.now_ms.borrow();
            if let Some(c) = self.core.as_mut() {
                c.send(player, data, now);
            }
        }

        fn receive(&mut self) -> Option<TransportEvent> {
            self.core.as_mut().and_then(|c| c.receive())
        }
    }

    #[test]
    fn lobby_handshake_duplicate_rejection_and_race_setup() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let now_ms = Rc::new(RefCell::new(0u32));

        let mut t_host = MockSessionTransport::new(&bus, &now_ms, 27877, 1);
        let mut t_c1 = MockSessionTransport::new(&bus, &now_ms, 43001, 2);
        let mut t_dup = MockSessionTransport::new(&bus, &now_ms, 43002, 3);

        let mut s_host = NetSession::new();
        let mut s_c1 = NetSession::new();
        let mut s_dup = NetSession::new();

        s_host.init(&mut t_host, 27877, "", DEFAULT_SEND_RATE_HZ);
        assert!(s_host.init_as_host(&mut t_host, b"HostNick"));

        s_c1.init(&mut t_c1, 27877, "127.0.0.1:27877", DEFAULT_SEND_RATE_HZ);
        s_dup.init(&mut t_dup, 27877, "127.0.0.1:27877", DEFAULT_SEND_RATE_HZ);

        for _ in 0..30 {
            *now_ms.borrow_mut() += 50;
            let now = f64::from(*now_ms.borrow());
            t_host.service();
            t_c1.service();
            t_dup.service();
            s_c1.poll_init_as_client(&mut t_c1, b"TruckerOne", now);
            s_dup.poll_init_as_client(&mut t_dup, b"HostNick", now);
            s_host.await_players(&mut t_host, b"HostNick");
        }

        assert_eq!(s_c1.role, SessionRole::Client);
        assert_eq!(s_c1.local_player_index, 1);
        assert_eq!(s_c1.lobby_slot, 1);
        assert_eq!(s_c1.host_nickname, b"HostNick");

        // Duplicate nickname rejected with 0xFF and closes session
        assert!(!s_dup.is_on);
        assert_eq!(s_dup.role, SessionRole::None);
        assert_eq!(s_host.players.count(), 2);

        // Host broadcasts RaceSetup -> client receives exact settings and lobby list
        let sent_setup = s_host.broadcast_race_setup(&mut t_host, 2, 50, 60, 40);
        let mut received = HostSettingsPoll::Pending;
        for _ in 0..20 {
            *now_ms.borrow_mut() += 20;
            t_host.service();
            t_c1.service();
            received = s_c1.receive_host_settings(&mut t_c1);
            if matches!(received, HostSettingsPoll::Received(_)) {
                break;
            }
        }
        assert_eq!(received, HostSettingsPoll::Received(sent_setup));
        assert_eq!(s_c1.players.count(), 2);
        assert_eq!(s_c1.players.nickname(0), Some(&b"HostNick"[..]));
        assert_eq!(s_c1.players.nickname(1), Some(&b"TruckerOne"[..]));
    }

    #[test]
    fn repeated_join_request_is_idempotent_and_overflow_rejected() {
        let mut players = MpPlayersData::new();
        for i in 0..8 {
            assert_eq!(
                players.try_add_player(format!("Player{i}").as_bytes()),
                Some(i as u8)
            );
        }
        // 9th player rejected
        assert_eq!(players.try_add_player(b"Player8"), None);
        // Duplicate rejected
        assert_eq!(players.try_add_player(b"Player0"), None);
        // Truncation to 15 bytes matches existing 15-byte nick
        let mut p2 = MpPlayersData::new();
        assert_eq!(p2.try_add_player(b"123456789012345AAA"), Some(0));
        assert_eq!(p2.try_add_player(b"123456789012345BBB"), None);

        // Repeated 902 join request from the same transport peer receives identical cached 901 answer
        struct CaptureTransport {
            inbox: std::collections::VecDeque<TransportEvent>,
            sent: Vec<(u32, Vec<u8>)>,
        }
        impl SessionTransport for CaptureTransport {
            fn configure(&mut self, _port: u16, _address: &str) {}
            fn host(&mut self, _max_players: usize) -> JoinResult {
                JoinResult::Ready
            }
            fn join(&mut self) -> JoinResult {
                JoinResult::Ready
            }
            fn close(&mut self) {}
            fn local_player_id(&self) -> u32 {
                1
            }
            fn remote_players(&self) -> Vec<u32> {
                vec![2]
            }
            fn send(&mut self, player: u32, data: &[u8]) {
                self.sent.push((player, data.to_vec()));
            }
            fn receive(&mut self) -> Option<TransportEvent> {
                self.inbox.pop_front()
            }
        }

        let mut req_msg = InetMessage::new();
        req_msg
            .add_data_block(
                MSG_JOIN_REQUEST,
                &JoinRequest {
                    nickname: b"ClientA".to_vec(),
                }
                .encode(),
            )
            .unwrap();
        let req_bytes = req_msg.into_bytes();
        let mut ct = CaptureTransport {
            inbox: std::collections::VecDeque::from([
                TransportEvent::GamePacket {
                    from: 2,
                    data: req_bytes.clone(),
                },
                TransportEvent::GamePacket {
                    from: 2,
                    data: req_bytes,
                },
            ]),
            sent: Vec::new(),
        };
        let mut host_sess = NetSession::new();
        host_sess.init(&mut ct, DEFAULT_PORT, "", DEFAULT_SEND_RATE_HZ);
        assert!(host_sess.init_as_host(&mut ct, b"HostA"));
        host_sess.await_players(&mut ct, b"HostA");
        assert_eq!(host_sess.players.count(), 2);
        assert_eq!(host_sess.players_count, 2);
        assert_eq!(ct.sent.len(), 2);
        assert_eq!(ct.sent[0], ct.sent[1]);
        let ans_msg = InetMessage::from_bytes(&ct.sent[0].1).unwrap();
        let ans = JoinAnswer::decode(ans_msg.find_data_block(MSG_JOIN_ANSWER).unwrap()).unwrap();
        assert_eq!(ans.player_index, 1);
        assert_eq!(ans.lobby_slot, 1);
    }

    #[test]
    fn other_client_leaving_does_not_trigger_host_disconnected() {
        struct ScriptedTransport {
            events: std::collections::VecDeque<TransportEvent>,
        }
        impl SessionTransport for ScriptedTransport {
            fn configure(&mut self, _port: u16, _address: &str) {}
            fn host(&mut self, _max_players: usize) -> JoinResult {
                JoinResult::Ready
            }
            fn join(&mut self) -> JoinResult {
                JoinResult::Ready
            }
            fn close(&mut self) {}
            fn local_player_id(&self) -> u32 {
                2
            }
            fn remote_players(&self) -> Vec<u32> {
                vec![1, 3]
            }
            fn send(&mut self, _player: u32, _data: &[u8]) {}
            fn receive(&mut self) -> Option<TransportEvent> {
                self.events.pop_front()
            }
        }

        let mut t = ScriptedTransport {
            events: std::collections::VecDeque::from([TransportEvent::PlayerLeft { player_id: 3 }]),
        };
        let mut s = NetSession::new();
        s.host_player = 1;
        assert_eq!(s.receive_host_settings(&mut t), HostSettingsPoll::Pending);
        t.events
            .push_back(TransportEvent::PlayerLeft { player_id: 1 });
        assert_eq!(
            s.receive_host_settings(&mut t),
            HostSettingsPoll::HostDisconnected
        );
    }

    #[test]
    fn oversized_host_nickname_is_truncated_instead_of_dropping_join() {
        struct CaptureTransport {
            inbox: std::collections::VecDeque<TransportEvent>,
            sent: Vec<(u32, Vec<u8>)>,
        }
        impl SessionTransport for CaptureTransport {
            fn configure(&mut self, _port: u16, _address: &str) {}
            fn host(&mut self, _max_players: usize) -> JoinResult {
                JoinResult::Ready
            }
            fn join(&mut self) -> JoinResult {
                JoinResult::Ready
            }
            fn close(&mut self) {}
            fn local_player_id(&self) -> u32 {
                HOST_PLAYER_ID
            }
            fn remote_players(&self) -> Vec<u32> {
                vec![2]
            }
            fn send(&mut self, player: u32, data: &[u8]) {
                self.sent.push((player, data.to_vec()));
            }
            fn receive(&mut self) -> Option<TransportEvent> {
                self.inbox.pop_front()
            }
        }

        let mut req_msg = InetMessage::new();
        req_msg
            .add_data_block(
                MSG_JOIN_REQUEST,
                &JoinRequest {
                    nickname: b"ClientA".to_vec(),
                }
                .encode(),
            )
            .unwrap();
        let mut ct = CaptureTransport {
            inbox: std::collections::VecDeque::from([TransportEvent::GamePacket {
                from: 2,
                data: req_msg.into_bytes(),
            }]),
            sent: Vec::new(),
        };

        let long_host_nick = vec![b'H'; JoinAnswer::MAX_HOST_NICK_BYTES + 20];
        let mut host = NetSession::new();
        host.init(&mut ct, DEFAULT_PORT, "", DEFAULT_SEND_RATE_HZ);
        assert!(host.init_as_host(&mut ct, &long_host_nick));
        host.await_players(&mut ct, &long_host_nick);

        assert_eq!(ct.sent.len(), 1);
        let ans_msg = InetMessage::from_bytes(&ct.sent[0].1).unwrap();
        let ans = JoinAnswer::decode(ans_msg.find_data_block(MSG_JOIN_ANSWER).unwrap()).unwrap();
        assert_eq!(ans.lobby_slot, 1);
        assert_eq!(ans.host_nickname.len(), JoinAnswer::MAX_HOST_NICK_BYTES - 1);
        assert_eq!(
            host.peer_lobby_slots(),
            BTreeMap::from([(HOST_PLAYER_ID, 0), (2, 1)])
        );
    }

    #[test]
    fn receive_host_settings_drains_unrelated_events_and_preserves_trailing_packets() {
        struct ScriptedTransport {
            events: std::collections::VecDeque<TransportEvent>,
        }
        impl SessionTransport for ScriptedTransport {
            fn configure(&mut self, _port: u16, _address: &str) {}
            fn host(&mut self, _max_players: usize) -> JoinResult {
                JoinResult::Ready
            }
            fn join(&mut self) -> JoinResult {
                JoinResult::Ready
            }
            fn close(&mut self) {}
            fn local_player_id(&self) -> u32 {
                2
            }
            fn remote_players(&self) -> Vec<u32> {
                vec![HOST_PLAYER_ID, 3]
            }
            fn send(&mut self, _player: u32, _data: &[u8]) {}
            fn receive(&mut self) -> Option<TransportEvent> {
                self.events.pop_front()
            }
        }

        let setup = RaceSetupRecord {
            race_type: 1,
            traffic_size: 5,
            weather: 0,
            day_size: 10,
            players_count: 2,
            nicknames: vec![b"Host".to_vec(), b"Client".to_vec()],
        };
        let mut setup_msg = InetMessage::new();
        setup_msg
            .add_data_block(MSG_RACE_SETUP, &setup.encode())
            .unwrap();
        let mut req_msg = InetMessage::new();
        req_msg
            .add_data_block(
                MSG_JOIN_REQUEST,
                &JoinRequest {
                    nickname: b"Late".to_vec(),
                }
                .encode(),
            )
            .unwrap();

        let mut t = ScriptedTransport {
            events: std::collections::VecDeque::from([
                TransportEvent::PlayerJoined { player_id: 3 },
                TransportEvent::GamePacket {
                    from: 3,
                    data: req_msg.into_bytes(),
                },
                TransportEvent::GamePacket {
                    from: HOST_PLAYER_ID,
                    data: setup_msg.into_bytes(),
                },
                TransportEvent::GamePacket {
                    from: HOST_PLAYER_ID,
                    data: b"post-setup".to_vec(),
                },
            ]),
        };
        let mut s = NetSession::new();
        s.host_player = HOST_PLAYER_ID;
        assert_eq!(
            s.receive_host_settings(&mut t),
            HostSettingsPoll::Received(setup)
        );
        // Packet queued after MSG_RACE_SETUP remains untouched for gameplay.
        assert_eq!(t.events.len(), 1);
    }

    #[test]
    fn lobby_middle_slot_disconnect_reclaims_slot_without_shifting_live_clients() {
        struct ScriptedHostTransport {
            inbox: std::collections::VecDeque<TransportEvent>,
            sent: Vec<(u32, Vec<u8>)>,
        }
        impl SessionTransport for ScriptedHostTransport {
            fn configure(&mut self, _port: u16, _address: &str) {}
            fn host(&mut self, _max_players: usize) -> JoinResult {
                JoinResult::Ready
            }
            fn join(&mut self) -> JoinResult {
                JoinResult::Ready
            }
            fn close(&mut self) {}
            fn local_player_id(&self) -> u32 {
                1
            }
            fn remote_players(&self) -> Vec<u32> {
                Vec::new()
            }
            fn send(&mut self, player: u32, data: &[u8]) {
                self.sent.push((player, data.to_vec()));
            }
            fn receive(&mut self) -> Option<TransportEvent> {
                self.inbox.pop_front()
            }
        }

        let make_join = |nick: &[u8]| {
            let mut m = InetMessage::new();
            m.add_data_block(
                MSG_JOIN_REQUEST,
                &JoinRequest {
                    nickname: nick.to_vec(),
                }
                .encode(),
            )
            .unwrap();
            m.as_bytes().to_vec()
        };

        let mut tr = ScriptedHostTransport {
            inbox: std::collections::VecDeque::from([
                TransportEvent::GamePacket {
                    from: 2,
                    data: make_join(b"Alice"),
                },
                TransportEvent::GamePacket {
                    from: 3,
                    data: make_join(b"Bob"),
                },
            ]),
            sent: Vec::new(),
        };

        let mut host = NetSession::new();
        host.init(&mut tr, DEFAULT_PORT, "", DEFAULT_SEND_RATE_HZ);
        assert!(host.init_as_host(&mut tr, b"Host"));
        host.await_players(&mut tr, b"Host");
        assert_eq!(host.players.count(), 3);
        assert_eq!(host.players_count, 3);

        // Alice (slot 1) disconnects; Bob MUST keep slot 2 and nicknames stay aligned.
        tr.inbox
            .push_back(TransportEvent::PlayerLeft { player_id: 2 });
        host.await_players(&mut tr, b"Host");
        assert_eq!(host.players.count(), 2);
        assert_eq!(host.players.nickname(1), None);
        assert_eq!(host.players.nickname(2), Some(&b"Bob"[..]));
        assert_eq!(host.players_count, 3);
        let setup_with_gap = host.broadcast_race_setup(&mut tr, 0, 10, 0, 10);
        assert_eq!(setup_with_gap.players_count, 3);
        assert_eq!(
            setup_with_gap.nicknames,
            vec![b"Host".to_vec(), Vec::new(), b"Bob".to_vec()]
        );

        // New client (or Alice rejoining) reuses free slot 1 without colliding with Bob's slot 2.
        tr.sent.clear();
        tr.inbox.push_back(TransportEvent::GamePacket {
            from: 4,
            data: make_join(b"Alice"),
        });
        host.await_players(&mut tr, b"Host");
        assert_eq!(host.players.count(), 3);
        assert_eq!(host.players.nickname(1), Some(&b"Alice"[..]));
        assert_eq!(host.players.nickname(2), Some(&b"Bob"[..]));
        let ans_msg = InetMessage::from_bytes(&tr.sent[0].1).unwrap();
        let ans = JoinAnswer::decode(ans_msg.find_data_block(MSG_JOIN_ANSWER).unwrap()).unwrap();
        assert_eq!(ans.player_index, 1);
        assert_eq!(ans.lobby_slot, 1);

        // Tail client (Bob, slot 2) leaves -> players_count shrinks back down to 2.
        tr.inbox
            .push_back(TransportEvent::PlayerLeft { player_id: 3 });
        host.await_players(&mut tr, b"Host");
        assert_eq!(host.players.count(), 2);
        assert_eq!(host.players_count, 2);
    }
}
