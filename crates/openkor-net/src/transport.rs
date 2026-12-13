//! King of the Road: Enhanced wire-compatible star-topology transport and LAN discovery.
//!
//! Mirrors the ENet 1.3.18 wire protocol byte-for-byte on ENet channel 0
//! and discovery port `port + 1`.

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, VecDeque};
use std::hash::BuildHasher;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::enet::{
    ENET_MAX_HOST_EVENT_BYTES, EnetEvent, EnetHost, PacketSocket, PeerId, PeerState,
    UdpPacketSocket, enet_time_difference,
};

pub const NET_PROTOCOL_VERSION: u32 = 1;
pub const PROTOCOL_TAG: u32 = 0x0047_4E4B; // "KNG\0" LE
pub const PROTOCOL_MAGIC: u32 = PROTOCOL_TAG | (NET_PROTOCOL_VERSION << 24);
pub const DEFAULT_PORT: u16 = 27877;
pub const HOST_PLAYER_ID: u32 = 1;
pub const ALL_PLAYERS: u32 = 0;
pub const REJECT_WRONG_VERSION: u32 = 1;
pub const HOST_ENET_PEER_SLOTS: usize = 32;

const PACKET_DATA: u8 = 0;
const PACKET_WELCOME: u8 = 1;
const PACKET_JOINED: u8 = 2;
const PACKET_LEFT: u8 = 3;
const DATA_HEADER_SIZE: usize = 1 + 2 * 4;

const DISCOVERY_QUERY: u16 = 1;
const DISCOVERY_REPLY: u16 = 2;
const DISCOVERY_PACKET_SIZE: usize = 8;
const CONNECT_RETRY_INTERVAL_MS: u32 = 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinResult {
    Ready,
    NotFound,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportEvent {
    PlayerJoined { player_id: u32 },
    PlayerLeft { player_id: u32 },
    GamePacket { from: u32, data: Vec<u8> },
}

/// 8-byte little-endian LAN discovery datagram on `port + 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscoveryPacket {
    pub magic: u32,
    pub kind: u16,
    pub port: u16,
}

impl DiscoveryPacket {
    pub fn reply(game_port: u16) -> Self {
        Self {
            magic: PROTOCOL_MAGIC,
            kind: DISCOVERY_REPLY,
            port: game_port,
        }
    }

    pub fn encode(&self) -> [u8; DISCOVERY_PACKET_SIZE] {
        let mut out = [0u8; DISCOVERY_PACKET_SIZE];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.kind.to_le_bytes());
        out[6..8].copy_from_slice(&self.port.to_le_bytes());
        out
    }

    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() != DISCOVERY_PACKET_SIZE {
            return None;
        }
        Some(Self {
            magic: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            kind: u16::from_le_bytes([raw[4], raw[5]]),
            port: u16::from_le_bytes([raw[6], raw[7]]),
        })
    }
}

/// Parses `"host"` or `"host:port"` (trimming leading spaces, ignoring port `0`),
/// trying direct IPv4 parsing before falling back to IPv4 DNS resolution.
pub fn parse_ipv4_address(address: &str, default_port: u16) -> Option<SocketAddrV4> {
    let trimmed = address.trim_start_matches(' ');
    if trimmed.is_empty() {
        return None;
    }
    let (host_part, port) = match trimmed.rsplit_once(':') {
        Some((h, p)) => {
            let parsed = p.parse::<u16>().ok().filter(|&v| v != 0);
            (h, parsed.unwrap_or(default_port))
        }
        None => (trimmed, default_port),
    };
    if let Ok(ip) = host_part.parse::<Ipv4Addr>() {
        return Some(SocketAddrV4::new(ip, port));
    }
    let resolved = (host_part, port).to_socket_addrs().ok()?;
    for addr in resolved {
        if let SocketAddr::V4(v4) = addr {
            return Some(v4);
        }
    }
    None
}

/// Synchronous star-topology transport state machine over injectable sockets.
pub struct TransportCore<S: PacketSocket> {
    enet: EnetHost<S>,
    discovery: Option<S>,
    is_host: bool,
    joined: bool,
    local_id: u32,
    next_id: u32,
    max_players: usize,
    port: u16,
    address: String,
    server_peer: Option<PeerId>,
    peer_players: BTreeMap<PeerId, u32>,
    players: Vec<u32>,
    events: VecDeque<TransportEvent>,
    queued_event_bytes: usize,
    last_query_ms: Option<u32>,
    protocol_magic: u32,
}

impl<S: PacketSocket> TransportCore<S> {
    pub fn new_host(
        game_socket: S,
        discovery_socket: Option<S>,
        port: u16,
        max_players: usize,
        seed: u32,
    ) -> Self {
        Self {
            enet: EnetHost::new(game_socket, HOST_ENET_PEER_SLOTS, 1, seed),
            discovery: discovery_socket,
            is_host: true,
            joined: true,
            local_id: HOST_PLAYER_ID,
            next_id: HOST_PLAYER_ID + 1,
            max_players: max_players.max(1),
            port,
            address: String::new(),
            server_peer: None,
            peer_players: BTreeMap::new(),
            players: Vec::new(),
            events: VecDeque::new(),
            queued_event_bytes: 0,
            last_query_ms: None,
            protocol_magic: PROTOCOL_MAGIC,
        }
    }

    pub fn new_client(
        game_socket: S,
        discovery_socket: Option<S>,
        port: u16,
        address: &str,
        seed: u32,
    ) -> Self {
        let trimmed = address.trim_start_matches(' ').to_string();
        Self {
            enet: EnetHost::new(game_socket, 1, 1, seed),
            discovery: discovery_socket,
            is_host: false,
            joined: false,
            local_id: 0,
            next_id: 0,
            max_players: 0,
            port,
            address: trimmed,
            server_peer: None,
            peer_players: BTreeMap::new(),
            players: Vec::new(),
            events: VecDeque::new(),
            queued_event_bytes: 0,
            last_query_ms: None,
            protocol_magic: PROTOCOL_MAGIC,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_protocol_magic_for_test(&mut self, magic: u32) {
        self.protocol_magic = magic;
    }

    pub fn is_host(&self) -> bool {
        self.is_host
    }

    pub fn is_joined(&self) -> bool {
        self.joined
    }

    pub fn local_player_id(&self) -> u32 {
        self.local_id
    }

    pub fn remote_players(&self) -> Vec<u32> {
        self.players.clone()
    }

    pub fn receive(&mut self) -> Option<TransportEvent> {
        let ev = self.events.pop_front()?;
        if let TransportEvent::GamePacket { ref data, .. } = ev {
            self.queued_event_bytes = self.queued_event_bytes.saturating_sub(data.len());
        }
        Some(ev)
    }

    pub fn send(&mut self, to: u32, payload: &[u8], now_ms: u32) {
        if self.local_id == 0 || payload.is_empty() || to == self.local_id {
            return;
        }
        let mut frame = Vec::with_capacity(DATA_HEADER_SIZE + payload.len());
        frame.push(PACKET_DATA);
        frame.extend_from_slice(&self.local_id.to_le_bytes());
        frame.extend_from_slice(&to.to_le_bytes());
        frame.extend_from_slice(payload);
        self.send_frame(to, None, &frame);
        self.enet.flush(now_ms);
    }

    pub fn service(&mut self, now_ms: u32) {
        self.service_without_dns(now_ms);
        if let Some((addr, port)) = self.take_pending_address_connect(now_ms)
            && let Some(target) = parse_ipv4_address(&addr, port)
        {
            self.connect_resolved(target);
        }
    }

    pub fn service_without_dns(&mut self, now_ms: u32) {
        while let Some(ev) = self.enet.service(now_ms) {
            match ev {
                EnetEvent::Connect { peer_id, data } => self.on_connect(peer_id, data),
                EnetEvent::Disconnect { peer_id, data } => {
                    if !self.is_host
                        && self.server_peer == Some(peer_id)
                        && data == REJECT_WRONG_VERSION
                    {
                        log::warn!(
                            "Net: host runs another game version (protocol {} expected)",
                            NET_PROTOCOL_VERSION
                        );
                    }
                    self.on_disconnect(peer_id);
                }
                EnetEvent::Receive { peer_id, data, .. } => self.on_packet(peer_id, &data),
            }
        }
        if self.is_host || (!self.joined && self.server_peer.is_none() && self.address.is_empty()) {
            if !self.is_host {
                self.send_discovery_query(now_ms);
            }
            self.service_discovery();
        }
    }

    pub fn take_pending_address_connect(&mut self, now_ms: u32) -> Option<(String, u16)> {
        if self.is_host || self.server_peer.is_some() || self.joined || self.address.is_empty() {
            return None;
        }
        if let Some(last) = self.last_query_ms
            && enet_time_difference(now_ms, last) < CONNECT_RETRY_INTERVAL_MS
        {
            return None;
        }
        self.last_query_ms = Some(now_ms);
        Some((self.address.clone(), self.port))
    }

    pub fn connect_resolved(&mut self, target: SocketAddrV4) {
        if !self.is_host && self.server_peer.is_none() && !self.joined {
            self.server_peer = self.enet.connect(target, 1, self.protocol_magic);
        }
    }

    pub fn begin_graceful_disconnect(&mut self) -> bool {
        let mut waiting = false;
        for slot in 0..self.enet.peer_count() {
            let pid = slot as PeerId;
            if self.enet.peer_state(pid) == PeerState::Connected {
                self.enet.disconnect_later(pid, 0);
                waiting = true;
            }
        }
        waiting
    }

    pub fn has_active_peers(&self) -> bool {
        (0..self.enet.peer_count())
            .any(|slot| self.enet.peer_state(slot as PeerId) != PeerState::Disconnected)
    }

    pub fn service_drain_once(&mut self, now_ms: u32) {
        while self.enet.service(now_ms).is_some() {}
    }

    fn send_discovery_query(&mut self, now_ms: u32) {
        if let Some(last) = self.last_query_ms
            && enet_time_difference(now_ms, last) < CONNECT_RETRY_INTERVAL_MS
        {
            return;
        }
        self.last_query_ms = Some(now_ms);

        let Some(disc) = self.discovery.as_mut() else {
            return;
        };
        let query = DiscoveryPacket {
            magic: self.protocol_magic,
            kind: DISCOVERY_QUERY,
            port: 0,
        }
        .encode();
        let disc_port = self.port.wrapping_add(1);
        let _ = disc.send_to(&query, SocketAddrV4::new(Ipv4Addr::BROADCAST, disc_port));
        // Same-machine host may not receive 255.255.255.255 broadcast; also send to loopback.
        let _ = disc.send_to(&query, SocketAddrV4::new(Ipv4Addr::LOCALHOST, disc_port));
    }

    fn service_discovery(&mut self) {
        let mut buf = [0u8; 32];
        for _ in 0..64 {
            let Some(disc) = self.discovery.as_mut() else {
                return;
            };
            let Ok(Some((len, from))) = disc.recv_from(&mut buf) else {
                return;
            };
            let Some(pkt) = DiscoveryPacket::decode(&buf[..len]) else {
                continue;
            };
            if pkt.magic != self.protocol_magic {
                continue;
            }
            if self.is_host && pkt.kind == DISCOVERY_QUERY {
                let reply = DiscoveryPacket::reply(self.port).encode();
                let _ = disc.send_to(&reply, from);
            } else if !self.is_host
                && pkt.kind == DISCOVERY_REPLY
                && self.server_peer.is_none()
                && !self.joined
                && self.address.is_empty()
                && pkt.port != 0
            {
                let target = SocketAddrV4::new(*from.ip(), pkt.port);
                self.server_peer = self.enet.connect(target, 1, self.protocol_magic);
            }
        }
    }

    fn on_connect(&mut self, peer_id: PeerId, data: u32) {
        if !self.is_host {
            return;
        }
        if data != self.protocol_magic {
            if (data & 0x00FF_FFFF) == PROTOCOL_TAG {
                log::warn!(
                    "Net: player rejected, protocol version {}, ours {}",
                    data >> 24,
                    NET_PROTOCOL_VERSION
                );
            }
            self.enet.disconnect(peer_id, REJECT_WRONG_VERSION);
            return;
        }
        if self.players.len() + 1 >= self.max_players {
            self.enet.disconnect(peer_id, 0);
            return;
        }

        let player = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);

        let mut welcome = Vec::with_capacity(2 + self.players.len());
        welcome.push(player);
        welcome.push(self.local_id);
        welcome.extend_from_slice(&self.players);
        self.send_control(peer_id, PACKET_WELCOME, &welcome);

        let existing_peers: Vec<PeerId> = self.peer_players.keys().copied().collect();
        for existing in existing_peers {
            self.send_control(existing, PACKET_JOINED, &[player]);
        }

        self.peer_players.insert(peer_id, player);
        self.players.push(player);
        self.events
            .push_back(TransportEvent::PlayerJoined { player_id: player });
    }

    fn on_disconnect(&mut self, peer_id: PeerId) {
        if self.is_host {
            let Some(player) = self.peer_players.remove(&peer_id) else {
                return;
            };
            self.remove_player(player);
            let remaining: Vec<PeerId> = self.peer_players.keys().copied().collect();
            for other in remaining {
                self.send_control(other, PACKET_LEFT, &[player]);
            }
            return;
        }

        if self.server_peer != Some(peer_id) {
            return;
        }
        self.server_peer = None;
        // Host lost: clear all known players while keeping `joined = true` so we do not
        // spuriously auto-reconnect (`NetTransport.cpp:385-393`).
        while self.joined && !self.players.is_empty() {
            let p = self.players[0];
            self.remove_player(p);
        }
    }

    fn on_packet(&mut self, peer_id: PeerId, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if data[0] == PACKET_DATA {
            if data.len() <= DATA_HEADER_SIZE {
                return;
            }
            let raw_from = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
            let to = u32::from_le_bytes([data[5], data[6], data[7], data[8]]);
            let payload = &data[DATA_HEADER_SIZE..];
            if !self.is_host {
                self.deliver(raw_from, payload);
                return;
            }
            // Host authenticates sender from the peer slot rather than trusting wire `from`.
            let Some(&from) = self.peer_players.get(&peer_id) else {
                return;
            };
            if to != self.local_id {
                let mut relayed = data.to_vec();
                relayed[1..5].copy_from_slice(&from.to_le_bytes());
                self.send_frame(to, Some(peer_id), &relayed);
            }
            if to == ALL_PLAYERS || to == self.local_id {
                self.deliver(from, payload);
            }
            return;
        }

        let value_count = (data.len() - 1) / 4;
        if self.is_host || self.server_peer != Some(peer_id) || value_count < 1 {
            return;
        }
        let read_u32 = |idx: usize| -> u32 {
            let off = 1 + idx * 4;
            u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let player = read_u32(0);
        match data[0] {
            PACKET_WELCOME => {
                self.local_id = player;
                self.players.clear();
                for i in 1..value_count {
                    self.players.push(read_u32(i));
                }
                self.joined = true;
            }
            PACKET_JOINED => {
                self.players.push(player);
                self.events
                    .push_back(TransportEvent::PlayerJoined { player_id: player });
            }
            PACKET_LEFT => {
                self.remove_player(player);
            }
            _ => {}
        }
    }

    fn deliver(&mut self, from: u32, payload: &[u8]) {
        if self.queued_event_bytes.saturating_add(payload.len()) > ENET_MAX_HOST_EVENT_BYTES {
            log::warn!(
                "Net: dropping incoming packet ({} bytes) from peer {from}: event queue cap reached",
                payload.len()
            );
            return;
        }
        self.queued_event_bytes = self.queued_event_bytes.saturating_add(payload.len());
        self.events.push_back(TransportEvent::GamePacket {
            from,
            data: payload.to_vec(),
        });
    }

    fn remove_player(&mut self, player: u32) {
        if let Some(pos) = self.players.iter().position(|&p| p == player) {
            self.players.remove(pos);
            self.events
                .push_back(TransportEvent::PlayerLeft { player_id: player });
        }
    }

    fn send_control(&mut self, peer_id: PeerId, kind: u8, values: &[u32]) {
        let mut frame = Vec::with_capacity(1 + values.len() * 4);
        frame.push(kind);
        for &v in values {
            frame.extend_from_slice(&v.to_le_bytes());
        }
        self.enet.send_reliable(peer_id, 0, &frame);
    }

    fn send_frame(&mut self, to: u32, except: Option<PeerId>, frame: &[u8]) {
        if !self.is_host {
            if let Some(srv) = self.server_peer
                && self.joined
            {
                self.enet.send_reliable(srv, 0, frame);
            }
        } else if to != ALL_PLAYERS {
            let target = self
                .peer_players
                .iter()
                .find_map(|(&pid, &pl)| (pl == to).then_some(pid));
            if let Some(pid) = target {
                self.enet.send_reliable(pid, 0, frame);
            }
        } else {
            let targets: Vec<PeerId> = self
                .peer_players
                .keys()
                .copied()
                .filter(|&pid| Some(pid) != except)
                .collect();
            for pid in targets {
                self.enet.send_reliable(pid, 0, frame);
            }
        }
    }
}

/// Abstract transport interface consumed by [`crate::session::NetSession`] so lobby logic
/// works over both live threaded UDP (`NetTransport`) and deterministic test cores.
pub trait SessionTransport {
    fn configure(&mut self, port: u16, address: &str);
    fn host(&mut self, max_players: usize) -> JoinResult;
    fn join(&mut self) -> JoinResult;
    fn close(&mut self);
    fn local_player_id(&self) -> u32;
    fn remote_players(&self) -> Vec<u32>;
    fn send(&mut self, player: u32, data: &[u8]);
    fn receive(&mut self) -> Option<TransportEvent>;
}

struct SharedState {
    core: Option<TransportCore<UdpPacketSocket>>,
    stop: bool,
    start_instant: Instant,
}

impl SharedState {
    fn now_ms(&self) -> u32 {
        self.start_instant.elapsed().as_millis() as u32
    }
}

/// Production UDP star transport running a 1 ms background service thread so world
/// loading never starves ENet keepalive pings/ACKs.
pub struct NetTransport {
    port: u16,
    address: String,
    shared: Arc<Mutex<SharedState>>,
    thread: Option<JoinHandle<()>>,
}

impl Default for NetTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl NetTransport {
    pub fn new() -> Self {
        Self {
            port: DEFAULT_PORT,
            address: String::new(),
            shared: Arc::new(Mutex::new(SharedState {
                core: None,
                stop: false,
                start_instant: Instant::now(),
            })),
            thread: None,
        }
    }

    pub fn configured_port(&self) -> u16 {
        self.port
    }

    pub fn configured_address(&self) -> &str {
        &self.address
    }

    fn start(&mut self, host: bool, max_players: usize) -> bool {
        self.close();
        let game_bind = if host {
            SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, self.port)
        } else {
            SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)
        };
        let Ok(game_socket) = UdpPacketSocket::bind(game_bind) else {
            log::warn!("Net: failed to bind UDP game socket on {game_bind}");
            return false;
        };

        let discovery_socket = if host {
            let disc_addr = SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, self.port.wrapping_add(1));
            match UdpPacketSocket::bind(disc_addr) {
                Ok(mut s) => {
                    let _ = s.set_broadcast(true);
                    Some(s)
                }
                Err(e) => {
                    log::debug!("Net: LAN discovery socket bind on {disc_addr} skipped: {e}");
                    None
                }
            }
        } else {
            match UdpPacketSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)) {
                Ok(mut s) => {
                    let _ = s.set_broadcast(true);
                    Some(s)
                }
                Err(_) => None,
            }
        };

        let now_instant = Instant::now();
        let seed = RandomState::new().hash_one((now_instant, self.port)) as u32;
        let core = if host {
            TransportCore::new_host(game_socket, discovery_socket, self.port, max_players, seed)
        } else {
            TransportCore::new_client(
                game_socket,
                discovery_socket,
                self.port,
                &self.address,
                seed,
            )
        };

        {
            let mut st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            st.core = Some(core);
            st.stop = false;
            st.start_instant = now_instant;
        }

        let shared_bg = Arc::clone(&self.shared);
        self.thread = Some(thread::spawn(move || {
            loop {
                let pending_dns = {
                    let mut st = shared_bg.lock().unwrap_or_else(|e| e.into_inner());
                    if st.stop {
                        return;
                    }
                    let now_ms = st.now_ms();
                    if let Some(core) = st.core.as_mut() {
                        core.service_without_dns(now_ms);
                        core.take_pending_address_connect(now_ms)
                    } else {
                        None
                    }
                };
                if let Some((addr, port)) = pending_dns
                    && let Some(target) = parse_ipv4_address(&addr, port)
                {
                    let mut st = shared_bg.lock().unwrap_or_else(|e| e.into_inner());
                    if st.stop {
                        return;
                    }
                    if let Some(core) = st.core.as_mut() {
                        core.connect_resolved(target);
                    }
                }
                thread::sleep(Duration::from_millis(1));
            }
        }));
        true
    }
}

impl SessionTransport for NetTransport {
    fn configure(&mut self, port: u16, address: &str) {
        self.port = port;
        self.address = address.trim_start_matches(' ').to_string();
    }

    fn host(&mut self, max_players: usize) -> JoinResult {
        if self.start(true, max_players) {
            JoinResult::Ready
        } else {
            JoinResult::Failed
        }
    }

    fn join(&mut self) -> JoinResult {
        {
            let st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(core) = st.core.as_ref()
                && !core.is_host()
            {
                return if core.is_joined() {
                    JoinResult::Ready
                } else {
                    JoinResult::NotFound
                };
            }
        }
        if self.start(false, 0) {
            JoinResult::NotFound
        } else {
            JoinResult::Failed
        }
    }

    fn close(&mut self) {
        if let Some(handle) = self.thread.take() {
            {
                let mut st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                st.stop = true;
            }
            let _ = handle.join();
        }
        let mut st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let start = st.start_instant;
        if let Some(mut core) = st.core.take() {
            // Drain pending outgoing packets cleanly before closing (`NetTransport.cpp:149-167`).
            let mut waiting = core.begin_graceful_disconnect();
            for _ in 0..50 {
                if !waiting {
                    break;
                }
                let now_ms = start.elapsed().as_millis() as u32;
                core.service_drain_once(now_ms);
                waiting = core.has_active_peers();
                if waiting {
                    thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }

    fn local_player_id(&self) -> u32 {
        let st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        st.core.as_ref().map(|c| c.local_player_id()).unwrap_or(0)
    }

    fn remote_players(&self) -> Vec<u32> {
        let st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        st.core
            .as_ref()
            .map(|c| c.remote_players())
            .unwrap_or_default()
    }

    fn send(&mut self, player: u32, data: &[u8]) {
        let mut st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let now_ms = st.now_ms();
        if let Some(core) = st.core.as_mut() {
            core.send(player, data, now_ms);
        }
    }

    fn receive(&mut self) -> Option<TransportEvent> {
        let mut st = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        st.core.as_mut().and_then(|c| c.receive())
    }
}

impl Drop for NetTransport {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enet::mock::{MockBusState, MockSocket};
    use std::cell::RefCell;
    use std::rc::Rc;

    fn pump_cores(cores: &mut [&mut TransportCore<MockSocket>], now: &mut u32, steps: usize) {
        for _ in 0..steps {
            *now = now.wrapping_add(10);
            for core in cores.iter_mut() {
                core.service(*now);
            }
        }
    }

    #[test]
    fn lan_discovery_connect_relay_and_sender_authentication() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = TransportCore::new_host(
            MockSocket::bind(&bus, 27877),
            Some(MockSocket::bind(&bus, 27878)),
            27877,
            8,
            1,
        );
        // Client A discovers host via LAN query on port+1
        let mut client_a = TransportCore::new_client(
            MockSocket::bind(&bus, 41001),
            Some(MockSocket::bind(&bus, 41002)),
            27877,
            "",
            2,
        );
        // Client B connects directly via IP:port
        let mut client_b = TransportCore::new_client(
            MockSocket::bind(&bus, 41003),
            None,
            27877,
            "  127.0.0.1:27877",
            3,
        );

        let mut now = 0u32;
        pump_cores(&mut [&mut host, &mut client_a, &mut client_b], &mut now, 25);

        assert!(client_a.is_joined());
        assert!(client_b.is_joined());
        let id_a = client_a.local_player_id();
        let id_b = client_b.local_player_id();
        assert_ne!(id_a, id_b);
        let mut actual_remotes = host.remote_players();
        actual_remotes.sort_unstable();
        let mut expected_remotes = vec![id_a, id_b];
        expected_remotes.sort_unstable();
        assert_eq!(actual_remotes, expected_remotes);

        // Drain join events
        while host.receive().is_some() {}
        while client_a.receive().is_some() {}
        while client_b.receive().is_some() {}

        // Client A broadcasts a packet -> host and Client B both receive with authenticated from = id_a
        client_a.send(ALL_PLAYERS, b"ping-all", now);
        // Client B unicasts to Client A -> host relays ONLY to Client A (not locally on host)
        client_b.send(id_a, b"secret-to-a", now);
        pump_cores(&mut [&mut host, &mut client_a, &mut client_b], &mut now, 10);

        assert_eq!(
            host.receive(),
            Some(TransportEvent::GamePacket {
                from: id_a,
                data: b"ping-all".to_vec(),
            })
        );
        assert_eq!(host.receive(), None);
        assert_eq!(
            client_b.receive(),
            Some(TransportEvent::GamePacket {
                from: id_a,
                data: b"ping-all".to_vec(),
            })
        );
        assert_eq!(
            client_a.receive(),
            Some(TransportEvent::GamePacket {
                from: id_b,
                data: b"secret-to-a".to_vec(),
            })
        );

        // Host disconnects -> Client A emits PlayerLeft for all known peers and stays joined=true
        host.begin_graceful_disconnect();
        pump_cores(&mut [&mut host, &mut client_a, &mut client_b], &mut now, 20);
        let mut left_ids = Vec::new();
        while let Some(ev) = client_a.receive() {
            if let TransportEvent::PlayerLeft { player_id } = ev {
                left_ids.push(player_id);
            }
        }
        assert_eq!(left_ids, vec![HOST_PLAYER_ID, id_b]);
        assert!(
            client_a.is_joined(),
            "client must retain joined=true after host disconnect to prevent auto-reconnect"
        );
    }

    #[test]
    fn wrong_protocol_version_rejected_by_host() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = TransportCore::new_host(MockSocket::bind(&bus, 27877), None, 27877, 8, 10);
        let mut bad_client = TransportCore::new_client(
            MockSocket::bind(&bus, 42001),
            None,
            27877,
            "127.0.0.1:27877",
            20,
        );
        bad_client.set_protocol_magic_for_test(PROTOCOL_TAG | (99 << 24));

        let mut now = 0u32;
        pump_cores(&mut [&mut host, &mut bad_client], &mut now, 30);
        assert!(!bad_client.is_joined());
        assert!(host.remote_players().is_empty());
        assert_eq!(host.receive(), None);
    }

    #[test]
    fn enforces_max_players_authenticates_spoofed_from_and_parses_addresses() {
        // Address parser edge cases
        assert_eq!(parse_ipv4_address("", 27877), None);
        assert_eq!(parse_ipv4_address("   ", 27877), None);
        assert_eq!(
            parse_ipv4_address("  127.0.0.1:0", 27877),
            Some(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877))
        );
        assert_eq!(
            parse_ipv4_address("127.0.0.1:29000", 27877),
            Some(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 29000))
        );
        assert_eq!(
            parse_ipv4_address("127.0.0.1:badport", 27877),
            Some(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877))
        );

        // Max players = 2 (host + 1 client); 2nd client must be rejected
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = TransportCore::new_host(MockSocket::bind(&bus, 27877), None, 27877, 2, 1);
        let mut c1 = TransportCore::new_client(
            MockSocket::bind(&bus, 44001),
            None,
            27877,
            "127.0.0.1:27877",
            2,
        );
        let mut c2 = TransportCore::new_client(
            MockSocket::bind(&bus, 44002),
            None,
            27877,
            "127.0.0.1:27877",
            3,
        );
        let mut now = 0u32;
        pump_cores(&mut [&mut host, &mut c1], &mut now, 20);
        assert!(c1.is_joined());
        while host.receive().is_some() {}

        pump_cores(&mut [&mut host, &mut c1, &mut c2], &mut now, 20);
        assert!(!c2.is_joined());
        assert_eq!(host.remote_players(), vec![2]);

        // Spoofed `from` in PACKET_DATA (claiming 999) must be overwritten by authenticated peer id (2)
        let mut spoofed = vec![PACKET_DATA];
        spoofed.extend_from_slice(&999u32.to_le_bytes());
        spoofed.extend_from_slice(&HOST_PLAYER_ID.to_le_bytes());
        spoofed.extend_from_slice(b"spoof-check");
        c1.enet.send_reliable(c1.server_peer.unwrap(), 0, &spoofed);
        pump_cores(&mut [&mut host, &mut c1], &mut now, 10);
        assert_eq!(
            host.receive(),
            Some(TransportEvent::GamePacket {
                from: 2,
                data: b"spoof-check".to_vec(),
            })
        );
    }

    #[test]
    fn real_udp_loopback_host_and_client() {
        // Bind ephemeral UDP port to avoid collisions across parallel tests
        let probe = UdpPacketSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let mut host = NetTransport::new();
        host.configure(port, "");
        assert_eq!(host.host(8), JoinResult::Ready);

        let mut client = NetTransport::new();
        client.configure(port, &format!("127.0.0.1:{port}"));
        let mut joined = false;
        for _ in 0..200 {
            if client.join() == JoinResult::Ready {
                joined = true;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(joined, "UDP loopback client failed to join");
        assert_eq!(client.local_player_id(), 2);

        client.send(ALL_PLAYERS, b"udp-hello");
        let mut got = None;
        for _ in 0..200 {
            if let Some(TransportEvent::GamePacket { from, data }) = host.receive() {
                got = Some((from, data));
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(got, Some((2, b"udp-hello".to_vec())));

        client.close();
        host.close();
    }

    #[test]
    #[ignore]
    fn c_enet_1_3_18_bidirectional_wire_interop() {
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};

        let bin = std::env::var("OPENKOR_ENET_INTEROP_BIN")
            .expect("set OPENKOR_ENET_INTEROP_BIN to compiled enet_interop path");
        let large: Vec<u8> = (0..5000usize)
            .map(|i| ((i * 29 + 7) & 0xFF) as u8)
            .collect();

        // Direction A: C ENet 1.3.18 host <-> Rust openkor-net client
        let probe_a = UdpPacketSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port_a = probe_a.local_addr().unwrap().port();
        drop(probe_a);

        let mut c_host = Command::new(&bin)
            .args(["host", &port_a.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn C ENet host");
        let mut reader = BufReader::new(c_host.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), "READY");

        let mut r_client = NetTransport::new();
        r_client.configure(port_a, &format!("127.0.0.1:{port_a}"));
        let mut joined = false;
        for _ in 0..300 {
            if r_client.join() == JoinResult::Ready {
                joined = true;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(joined, "Rust client failed to join C ENet 1.3.18 host");
        assert_eq!(r_client.local_player_id(), 2);

        r_client.send(HOST_PLAYER_ID, b"hello");
        r_client.send(HOST_PLAYER_ID, &large);
        let mut got_reply = false;
        for _ in 0..400 {
            if let Some(TransportEvent::GamePacket { from, data }) = r_client.receive()
                && from == HOST_PLAYER_ID
                && data == large
            {
                got_reply = true;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            got_reply,
            "Rust client did not receive 5000B fragmented reply from C ENet host"
        );
        // Hold connection >1.2s so C ENet sends automatic BANDWIDTH_LIMIT + PING keepalives
        thread::sleep(Duration::from_millis(1200));
        r_client.close();
        let status_a = c_host.wait().unwrap();
        assert!(status_a.success(), "C ENet host failed with {status_a}");

        // Direction B: Rust openkor-net host <-> C ENet 1.3.18 client
        let probe_b = UdpPacketSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port_b = probe_b.local_addr().unwrap().port();
        drop(probe_b);

        let mut r_host = NetTransport::new();
        r_host.configure(port_b, "");
        assert_eq!(r_host.host(8), JoinResult::Ready);

        let mut c_client = Command::new(&bin)
            .args(["client", &port_b.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn C ENet client");

        let mut got_small = false;
        let mut got_large = false;
        let mut got_left = false;
        for _ in 0..600 {
            while let Some(ev) = r_host.receive() {
                match ev {
                    TransportEvent::GamePacket { from: 2, data } if data == b"hello" => {
                        got_small = true;
                        r_host.send(2, &large);
                    }
                    TransportEvent::GamePacket { from: 2, data } if data == large => {
                        got_large = true;
                    }
                    TransportEvent::PlayerLeft { player_id: 2 } => {
                        got_left = true;
                    }
                    _ => {}
                }
            }
            if got_small && got_large && got_left {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let status_b = c_client.wait().unwrap();
        r_host.close();
        assert!(status_b.success(), "C ENet client failed with {status_b}");
        assert!(got_small && got_large && got_left);
    }

    #[test]
    fn transport_receive_queue_enforces_event_byte_cap() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut core = TransportCore::new_host(MockSocket::bind(&bus, 27877), None, 27877, 4, 1);
        let chunk = vec![0xABu8; 4 * 1024 * 1024]; // 4 MiB
        // Queue up to 32 MiB (8 chunks), then the 9th must be dropped instead of growing unbounded.
        for _ in 0..10 {
            core.deliver(2, &chunk);
        }
        assert_eq!(core.events.len(), 8);
        assert_eq!(core.queued_event_bytes, ENET_MAX_HOST_EVENT_BYTES);

        // Draining via `receive()` releases capacity so subsequent packets are accepted again.
        let popped = core.receive();
        assert!(matches!(
            popped,
            Some(TransportEvent::GamePacket { from: 2, .. })
        ));
        assert_eq!(core.queued_event_bytes, 7 * chunk.len());
        core.deliver(2, &chunk);
        assert_eq!(core.events.len(), 8);
        assert_eq!(core.queued_event_bytes, ENET_MAX_HOST_EVENT_BYTES);
    }

    #[test]
    fn joined_client_stops_polling_discovery_socket() {
        use std::cell::Cell;

        struct CountingSocket {
            inner: MockSocket,
            recv_calls: Rc<Cell<usize>>,
        }
        impl PacketSocket for CountingSocket {
            fn local_addr(&self) -> std::io::Result<SocketAddrV4> {
                self.inner.local_addr()
            }
            fn send_to(&mut self, data: &[u8], to: SocketAddrV4) -> std::io::Result<usize> {
                self.inner.send_to(data, to)
            }
            fn recv_from(
                &mut self,
                buf: &mut [u8],
            ) -> std::io::Result<Option<(usize, SocketAddrV4)>> {
                self.recv_calls.set(self.recv_calls.get() + 1);
                self.inner.recv_from(buf)
            }
            fn set_broadcast(&mut self, broadcast: bool) -> std::io::Result<()> {
                self.inner.set_broadcast(broadcast)
            }
        }

        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = TransportCore::new_host(
            MockSocket::bind(&bus, DEFAULT_PORT),
            Some(MockSocket::bind(&bus, DEFAULT_PORT + 1)),
            DEFAULT_PORT,
            4,
            1,
        );
        let recv_calls = Rc::new(Cell::new(0));
        let client_disc = CountingSocket {
            inner: MockSocket::bind(&bus, 45001),
            recv_calls: Rc::clone(&recv_calls),
        };
        let mut client = TransportCore::new_client(
            CountingSocket {
                inner: MockSocket::bind(&bus, 45000),
                recv_calls: Rc::new(Cell::new(0)),
            },
            Some(client_disc),
            DEFAULT_PORT,
            "",
            2,
        );

        let mut now_ms = 0u32;
        while !client.is_joined() && now_ms < 5_000 {
            host.service_without_dns(now_ms);
            client.service_without_dns(now_ms);
            now_ms += 20;
        }
        assert!(client.is_joined());
        let polls_before = recv_calls.get();
        assert!(polls_before > 0);

        for _ in 0..20 {
            now_ms += 20;
            client.service_without_dns(now_ms);
        }
        assert_eq!(
            recv_calls.get(),
            polls_before,
            "joined client must not poll discovery socket"
        );
    }
}
