//! Pure-Rust (`#![forbid(unsafe_code)]`) ENet 1.3.18 wire-compatible UDP protocol
//! implementing channel-0 reliable ordered delivery, fragmentation/reassembly,
//! session-ID negotiation, keepalive pings, retransmission, and graceful disconnect.

use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};

// ---- Exact ENet 1.3.18 protocol constants (`enet.h`, `protocol.h`) ----

pub const ENET_HOST_DEFAULT_MTU: u32 = 1392;
pub const ENET_PROTOCOL_MINIMUM_MTU: u32 = 576;
pub const ENET_PROTOCOL_MAXIMUM_MTU: u32 = 4096;
pub const ENET_PROTOCOL_MINIMUM_WINDOW_SIZE: u32 = 4096;
pub const ENET_PROTOCOL_MAXIMUM_WINDOW_SIZE: u32 = 65536;
pub const ENET_PROTOCOL_MINIMUM_CHANNEL_COUNT: u32 = 1;
pub const ENET_PROTOCOL_MAXIMUM_CHANNEL_COUNT: u32 = 255;
pub const ENET_PROTOCOL_MAXIMUM_PEER_ID: u16 = 0x0FFF;
pub const ENET_PROTOCOL_MAXIMUM_FRAGMENT_COUNT: u32 = 1024 * 1024;
pub const ENET_MAX_PACKET_SIZE: usize = 4 * 1024 * 1024;
pub const ENET_MAX_WAITING_DATA: usize = 16 * 1024 * 1024;
pub const ENET_MAX_PACKET_COMMANDS: usize = 32;
pub const ENET_MAX_PENDING_ACKS: usize = 256;
pub const ENET_MAX_OUTGOING_DATA_BYTES: usize = ENET_MAX_WAITING_DATA;
pub const ENET_MAX_HOST_EVENT_BYTES: usize = ENET_MAX_WAITING_DATA * 2;

const ENET_PEER_DEFAULT_ROUND_TRIP_TIME: u32 = 500;
const ENET_PEER_MIN_RTO_MS: u32 = 50;
const ENET_PEER_PING_INTERVAL: u32 = 500;
const ENET_PEER_TIMEOUT_LIMIT: u32 = 32;
const ENET_PEER_TIMEOUT_MINIMUM: u32 = 5000;
const ENET_PEER_TIMEOUT_MAXIMUM: u32 = 30000;
const ENET_PEER_THROTTLE_INTERVAL: u32 = 5000;
const ENET_PEER_THROTTLE_ACCELERATION: u32 = 2;
const ENET_PEER_THROTTLE_DECELERATION: u32 = 2;
const ENET_PEER_RELIABLE_WINDOWS: u16 = 16;
const ENET_PEER_RELIABLE_WINDOW_SIZE: u16 = 0x1000;
const ENET_PEER_FREE_RELIABLE_WINDOWS: u16 = 8;
const ENET_MAX_SAFE_FRAGMENT_COUNT: u32 =
    (ENET_PEER_FREE_RELIABLE_WINDOWS as u32 - 1) * ENET_PEER_RELIABLE_WINDOW_SIZE as u32;

const HEADER_SHORT_SIZE: usize = 2;
const HEADER_FULL_SIZE: usize = 4;
const CMD_HEADER_SIZE: usize = 4;
const CMD_ACK_SIZE: usize = 8;
const CMD_CONNECT_SIZE: usize = 48;
const CMD_VERIFY_CONNECT_SIZE: usize = 44;
const CMD_DISCONNECT_SIZE: usize = 8;
const CMD_PING_SIZE: usize = 4;
const CMD_SEND_RELIABLE_SIZE: usize = 6;
const CMD_SEND_UNRELIABLE_SIZE: usize = 8;
const CMD_SEND_FRAGMENT_SIZE: usize = 24;
const CMD_SEND_UNSEQUENCED_SIZE: usize = 8;
const CMD_BANDWIDTH_LIMIT_SIZE: usize = 12;
const CMD_THROTTLE_CONFIGURE_SIZE: usize = 16;

const CMD_NONE: u8 = 0;
const CMD_ACKNOWLEDGE: u8 = 1;
const CMD_CONNECT: u8 = 2;
const CMD_VERIFY_CONNECT: u8 = 3;
const CMD_DISCONNECT: u8 = 4;
const CMD_PING: u8 = 5;
const CMD_SEND_RELIABLE: u8 = 6;
const CMD_SEND_UNRELIABLE: u8 = 7;
const CMD_SEND_FRAGMENT: u8 = 8;
const CMD_SEND_UNSEQUENCED: u8 = 9;
const CMD_BANDWIDTH_LIMIT: u8 = 10;
const CMD_THROTTLE_CONFIGURE: u8 = 11;
const CMD_SEND_UNRELIABLE_FRAGMENT: u8 = 12;
const CMD_COUNT: u8 = 13;
const CMD_MASK: u8 = 0x0F;

const CMD_FLAG_ACKNOWLEDGE: u8 = 1 << 7;
const CMD_FLAG_UNSEQUENCED: u8 = 1 << 6;
const HEADER_FLAG_COMPRESSED: u16 = 1 << 14;
const HEADER_FLAG_SENT_TIME: u16 = 1 << 15;
const HEADER_FLAG_MASK: u16 = HEADER_FLAG_COMPRESSED | HEADER_FLAG_SENT_TIME;
const HEADER_SESSION_MASK: u16 = 3 << 12;
const HEADER_SESSION_SHIFT: u16 = 12;
const CONTROL_CHANNEL_ID: u8 = 0xFF;

const COMMAND_SIZES: [usize; CMD_COUNT as usize] = [
    0,
    CMD_ACK_SIZE,
    CMD_CONNECT_SIZE,
    CMD_VERIFY_CONNECT_SIZE,
    CMD_DISCONNECT_SIZE,
    CMD_PING_SIZE,
    CMD_SEND_RELIABLE_SIZE,
    CMD_SEND_UNRELIABLE_SIZE,
    CMD_SEND_FRAGMENT_SIZE,
    CMD_SEND_UNSEQUENCED_SIZE,
    CMD_BANDWIDTH_LIMIT_SIZE,
    CMD_THROTTLE_CONFIGURE_SIZE,
    CMD_SEND_FRAGMENT_SIZE,
];

/// Wrapping 32-bit millisecond comparison matching `enet/time.h`.
#[inline]
pub fn enet_time_less(a: u32, b: u32) -> bool {
    a != b && b.wrapping_sub(a) < 0x8000_0000
}

#[inline]
pub fn enet_time_greater_equal(a: u32, b: u32) -> bool {
    !enet_time_less(a, b)
}

#[inline]
pub fn enet_time_difference(a: u32, b: u32) -> u32 {
    let d = a.wrapping_sub(b);
    if d >= 0x8000_0000 {
        b.wrapping_sub(a)
    } else {
        d
    }
}

/// Injectable non-blocking IPv4 datagram socket abstraction (UDP in production,
/// deterministic in-memory bus in tests).
pub trait PacketSocket {
    fn local_addr(&self) -> io::Result<SocketAddrV4>;
    fn send_to(&mut self, buf: &[u8], addr: SocketAddrV4) -> io::Result<usize>;
    /// Returns `Ok(None)` when no datagram is available (`WouldBlock`).
    fn recv_from(&mut self, buf: &mut [u8]) -> io::Result<Option<(usize, SocketAddrV4)>>;
    fn set_broadcast(&mut self, broadcast: bool) -> io::Result<()>;
}

/// Standard OS IPv4 non-blocking UDP socket with Windows `WSAECONNRESET` resilience.
pub struct UdpPacketSocket {
    socket: UdpSocket,
}

impl UdpPacketSocket {
    pub fn bind(addr: SocketAddrV4) -> io::Result<Self> {
        let socket = UdpSocket::bind(SocketAddr::V4(addr))?;
        socket.set_nonblocking(true)?;
        Ok(Self { socket })
    }
}

impl PacketSocket for UdpPacketSocket {
    fn local_addr(&self) -> io::Result<SocketAddrV4> {
        match self.socket.local_addr()? {
            SocketAddr::V4(v4) => Ok(v4),
            SocketAddr::V6(_) => Err(io::Error::new(
                io::ErrorKind::AddrNotAvailable,
                "expected IPv4 socket",
            )),
        }
    }

    fn send_to(&mut self, buf: &[u8], addr: SocketAddrV4) -> io::Result<usize> {
        self.socket.send_to(buf, SocketAddr::V4(addr))
    }

    fn recv_from(&mut self, buf: &mut [u8]) -> io::Result<Option<(usize, SocketAddrV4)>> {
        loop {
            match self.socket.recv_from(buf) {
                Ok((len, SocketAddr::V4(v4))) => return Ok(Some((len, v4))),
                Ok((_, SocketAddr::V6(_))) => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                // Windows returns WSAECONNRESET (ConnectionReset) after sending to a closed UDP
                // port; ignore it and keep draining matching ENet `win32.c:382-386`.
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::ConnectionReset
                            | io::ErrorKind::Interrupted
                            | io::ErrorKind::ConnectionRefused
                    ) =>
                {
                    continue;
                }
                // Oversized UDP datagrams on Windows report WSAEMSGSIZE (raw 10040).
                Err(e) if e.raw_os_error() == Some(10040) => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn set_broadcast(&mut self, broadcast: bool) -> io::Result<()> {
        self.socket.set_broadcast(broadcast)
    }
}

/// Identifies a peer slot inside an [`EnetHost`].
pub type PeerId = u16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerState {
    Disconnected,
    Connecting,
    AcknowledgingConnect,
    ConnectionPending,
    ConnectionSucceeded,
    Connected,
    DisconnectLater,
    Disconnecting,
    AcknowledgingDisconnect,
    Zombie,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnetEvent {
    Connect {
        peer_id: PeerId,
        data: u32,
    },
    Disconnect {
        peer_id: PeerId,
        data: u32,
    },
    Receive {
        peer_id: PeerId,
        channel_id: u8,
        data: Vec<u8>,
    },
}

#[derive(Debug, Clone)]
struct PendingAck {
    command_byte: u8,
    channel_id: u8,
    reliable_seq: u16,
    sent_time: u16,
}

#[derive(Debug, Clone)]
struct OutgoingCommand {
    command_byte: u8,
    channel_id: u8,
    reliable_seq: u16,
    command_payload: Vec<u8>,
    data_payload: Vec<u8>,
    send_attempts: u32,
    sent_time: u32,
    round_trip_timeout: u32,
    is_data_packet: bool,
}

#[derive(Debug, Clone)]
struct IncomingReliable {
    data: Vec<u8>,
    fragment_count: u32,
    fragments_remaining: u32,
    base_frag_len: usize,
    received_bitmap: Vec<u32>,
    charged_bytes: usize,
}

#[derive(Debug, Clone, Default)]
struct ReliableChannel {
    outgoing_reliable_seq: u16,
    incoming_reliable_seq: u16,
    incoming_reliable: BTreeMap<u16, IncomingReliable>,
}

#[derive(Debug, Clone)]
struct EnetPeer {
    incoming_peer_id: u16,
    outgoing_peer_id: u16,
    incoming_session_id: u8,
    outgoing_session_id: u8,
    state: PeerState,
    address: SocketAddrV4,
    connect_id: u32,
    mtu: u32,
    window_size: u32,
    channel_count: u32,
    packet_throttle_interval: u32,
    packet_throttle_acceleration: u32,
    packet_throttle_deceleration: u32,
    event_data: u32,
    round_trip_time: u32,
    round_trip_time_variance: u32,
    last_receive_time: u32,
    earliest_timeout: u32,
    next_timeout: u32,
    outgoing_control_seq: u16,
    reliable_data_in_transit: u32,
    total_waiting_data: usize,
    outgoing_data_bytes: usize,
    channels: Vec<ReliableChannel>,
    acknowledgements: VecDeque<PendingAck>,
    outgoing_control: VecDeque<OutgoingCommand>,
    outgoing_data: VecDeque<OutgoingCommand>,
    sent_reliable: VecDeque<OutgoingCommand>,
    dispatched_packets: VecDeque<(u8, Vec<u8>)>,
}

impl EnetPeer {
    fn new(slot: u16, mtu: u32) -> Self {
        Self {
            incoming_peer_id: slot,
            outgoing_peer_id: ENET_PROTOCOL_MAXIMUM_PEER_ID,
            incoming_session_id: 0xFF,
            outgoing_session_id: 0xFF,
            state: PeerState::Disconnected,
            address: SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0),
            connect_id: 0,
            mtu,
            window_size: ENET_PROTOCOL_MAXIMUM_WINDOW_SIZE,
            channel_count: 0,
            packet_throttle_interval: ENET_PEER_THROTTLE_INTERVAL,
            packet_throttle_acceleration: ENET_PEER_THROTTLE_ACCELERATION,
            packet_throttle_deceleration: ENET_PEER_THROTTLE_DECELERATION,
            event_data: 0,
            round_trip_time: ENET_PEER_DEFAULT_ROUND_TRIP_TIME,
            round_trip_time_variance: 0,
            last_receive_time: 0,
            earliest_timeout: 0,
            next_timeout: 0,
            outgoing_control_seq: 0,
            reliable_data_in_transit: 0,
            total_waiting_data: 0,
            outgoing_data_bytes: 0,
            channels: Vec::new(),
            acknowledgements: VecDeque::new(),
            outgoing_control: VecDeque::new(),
            outgoing_data: VecDeque::new(),
            sent_reliable: VecDeque::new(),
            dispatched_packets: VecDeque::new(),
        }
    }

    /// Resets peer state while preserving `incoming_session_id` / `outgoing_session_id`
    /// across reconnects (matching `enet_peer_reset` in `peer.c:382-436`).
    fn reset(&mut self, host_mtu: u32) {
        self.outgoing_peer_id = ENET_PROTOCOL_MAXIMUM_PEER_ID;
        self.connect_id = 0;
        self.state = PeerState::Disconnected;
        self.address = SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0);
        self.mtu = host_mtu;
        self.window_size = ENET_PROTOCOL_MAXIMUM_WINDOW_SIZE;
        self.channel_count = 0;
        self.packet_throttle_interval = ENET_PEER_THROTTLE_INTERVAL;
        self.packet_throttle_acceleration = ENET_PEER_THROTTLE_ACCELERATION;
        self.packet_throttle_deceleration = ENET_PEER_THROTTLE_DECELERATION;
        self.event_data = 0;
        self.round_trip_time = ENET_PEER_DEFAULT_ROUND_TRIP_TIME;
        self.round_trip_time_variance = 0;
        self.last_receive_time = 0;
        self.earliest_timeout = 0;
        self.next_timeout = 0;
        self.outgoing_control_seq = 0;
        self.reset_queues();
    }

    fn reset_queues(&mut self) {
        self.acknowledgements.clear();
        self.outgoing_control.clear();
        self.outgoing_data.clear();
        self.sent_reliable.clear();
        self.dispatched_packets.clear();
        self.channels.clear();
        self.channel_count = 0;
        self.reliable_data_in_transit = 0;
        self.total_waiting_data = 0;
        self.outgoing_data_bytes = 0;
    }

    fn has_outgoing_commands(&self) -> bool {
        !self.outgoing_control.is_empty()
            || !self.outgoing_data.is_empty()
            || !self.sent_reliable.is_empty()
    }

    fn next_seq(&mut self, channel_id: u8) -> u16 {
        if channel_id == CONTROL_CHANNEL_ID {
            self.outgoing_control_seq = self.outgoing_control_seq.wrapping_add(1);
            self.outgoing_control_seq
        } else {
            let ch = &mut self.channels[usize::from(channel_id)];
            ch.outgoing_reliable_seq = ch.outgoing_reliable_seq.wrapping_add(1);
            ch.outgoing_reliable_seq
        }
    }

    fn queue_control(&mut self, command_byte: u8, channel_id: u8, command_payload: Vec<u8>) {
        let reliable_seq = if (command_byte & CMD_FLAG_ACKNOWLEDGE) != 0 {
            self.next_seq(channel_id)
        } else {
            0
        };
        self.outgoing_control.push_back(OutgoingCommand {
            command_byte,
            channel_id,
            reliable_seq,
            command_payload,
            data_payload: Vec::new(),
            send_attempts: 0,
            sent_time: 0,
            round_trip_timeout: 0,
            is_data_packet: false,
        });
    }

    fn queue_disconnect_now(
        &mut self,
        data: u32,
        host_mtu: u32,
    ) -> Option<(SocketAddrV4, Vec<u8>)> {
        if matches!(
            self.state,
            PeerState::Disconnecting
                | PeerState::Disconnected
                | PeerState::AcknowledgingDisconnect
                | PeerState::Zombie
        ) {
            return None;
        }
        let was_connected = matches!(
            self.state,
            PeerState::Connected | PeerState::DisconnectLater
        );
        self.reset_queues();
        if was_connected {
            self.queue_control(
                CMD_DISCONNECT | CMD_FLAG_ACKNOWLEDGE,
                CONTROL_CHANNEL_ID,
                data.to_be_bytes().to_vec(),
            );
            self.state = PeerState::Disconnecting;
            None
        } else {
            let mut header_flags = 0u16;
            if self.outgoing_peer_id < ENET_PROTOCOL_MAXIMUM_PEER_ID {
                header_flags |= u16::from(self.outgoing_session_id) << HEADER_SESSION_SHIFT;
            }
            let peer_word = self.outgoing_peer_id | header_flags;
            let mut pkt = Vec::with_capacity(HEADER_SHORT_SIZE + CMD_DISCONNECT_SIZE);
            pkt.extend_from_slice(&peer_word.to_be_bytes());
            pkt.push(CMD_DISCONNECT | CMD_FLAG_UNSEQUENCED);
            pkt.push(CONTROL_CHANNEL_ID);
            pkt.extend_from_slice(&0u16.to_be_bytes());
            pkt.extend_from_slice(&data.to_be_bytes());
            let addr = self.address;
            self.reset(host_mtu);
            Some((addr, pkt))
        }
    }

    fn queue_disconnect_later(
        &mut self,
        data: u32,
        host_mtu: u32,
    ) -> Option<(SocketAddrV4, Vec<u8>)> {
        if matches!(
            self.state,
            PeerState::Connected | PeerState::DisconnectLater
        ) && self.has_outgoing_commands()
        {
            self.state = PeerState::DisconnectLater;
            self.event_data = data;
            None
        } else {
            self.queue_disconnect_now(data, host_mtu)
        }
    }
}

/// Pure-Rust ENet 1.3.18 host over an injectable [`PacketSocket`].
pub struct EnetHost<S: PacketSocket> {
    socket: S,
    mtu: u32,
    channel_limit: u32,
    random_seed: u32,
    peers: Vec<EnetPeer>,
    events: VecDeque<EnetEvent>,
    queued_event_bytes: usize,
    recv_buf: Vec<u8>,
}

impl<S: PacketSocket> EnetHost<S> {
    pub fn new(socket: S, peer_count: usize, channel_limit: u32, seed: u32) -> Self {
        let clamped_peers = peer_count.min(ENET_PROTOCOL_MAXIMUM_PEER_ID as usize);
        let channel_limit = channel_limit.clamp(
            ENET_PROTOCOL_MINIMUM_CHANNEL_COUNT,
            ENET_PROTOCOL_MAXIMUM_CHANNEL_COUNT,
        );
        let peers = (0..clamped_peers)
            .map(|i| EnetPeer::new(i as u16, ENET_HOST_DEFAULT_MTU))
            .collect();
        Self {
            socket,
            mtu: ENET_HOST_DEFAULT_MTU,
            channel_limit,
            random_seed: seed,
            peers,
            events: VecDeque::new(),
            queued_event_bytes: 0,
            recv_buf: vec![0u8; ENET_PROTOCOL_MAXIMUM_MTU as usize + 64],
        }
    }

    pub fn socket(&self) -> &S {
        &self.socket
    }

    pub fn socket_mut(&mut self) -> &mut S {
        &mut self.socket
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub fn peer_state(&self, peer_id: PeerId) -> PeerState {
        self.peers
            .get(usize::from(peer_id))
            .map(|p| p.state)
            .unwrap_or(PeerState::Disconnected)
    }

    pub fn peer_address(&self, peer_id: PeerId) -> Option<SocketAddrV4> {
        self.peers.get(usize::from(peer_id)).map(|p| p.address)
    }

    pub fn next_random(&mut self) -> u32 {
        // Mulberry32 PRNG matching ENet 1.3.18 `host.c:165-172`
        self.random_seed = self.random_seed.wrapping_add(0x6D2B_79F5);
        let mut t = self.random_seed;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        t ^ (t >> 14)
    }

    /// Initiates a connection to `address` with `channel_count` and big-endian `data`.
    pub fn connect(
        &mut self,
        address: SocketAddrV4,
        channel_count: u32,
        data: u32,
    ) -> Option<PeerId> {
        let slot = self
            .peers
            .iter()
            .position(|p| p.state == PeerState::Disconnected)?;
        let ch_count = channel_count.clamp(ENET_PROTOCOL_MINIMUM_CHANNEL_COUNT, self.channel_limit);
        let mut connect_id = self.next_random();
        if connect_id == 0 {
            connect_id = 1;
        }
        let host_mtu = self.mtu;
        let peer = &mut self.peers[slot];
        peer.reset(host_mtu);
        peer.state = PeerState::Connecting;
        peer.address = address;
        peer.connect_id = connect_id;
        peer.channel_count = ch_count;
        peer.channels = vec![ReliableChannel::default(); ch_count as usize];

        let mut payload = Vec::with_capacity(CMD_CONNECT_SIZE - CMD_HEADER_SIZE);
        payload.extend_from_slice(&peer.incoming_peer_id.to_be_bytes());
        payload.push(peer.incoming_session_id);
        payload.push(peer.outgoing_session_id);
        payload.extend_from_slice(&peer.mtu.to_be_bytes());
        payload.extend_from_slice(&peer.window_size.to_be_bytes());
        payload.extend_from_slice(&ch_count.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes()); // incomingBandwidth
        payload.extend_from_slice(&0u32.to_be_bytes()); // outgoingBandwidth
        payload.extend_from_slice(&peer.packet_throttle_interval.to_be_bytes());
        payload.extend_from_slice(&peer.packet_throttle_acceleration.to_be_bytes());
        payload.extend_from_slice(&peer.packet_throttle_deceleration.to_be_bytes());
        // connectID is opaque (stored verbatim without byte-swap across CONNECT/VERIFY_CONNECT)
        payload.extend_from_slice(&connect_id.to_ne_bytes());
        payload.extend_from_slice(&data.to_be_bytes());

        peer.queue_control(
            CMD_CONNECT | CMD_FLAG_ACKNOWLEDGE,
            CONTROL_CHANNEL_ID,
            payload,
        );
        Some(slot as PeerId)
    }

    /// Queues a reliable ordered packet on `channel_id` (fragmenting if > `mtu - 4 - 28`).
    pub fn send_reliable(&mut self, peer_id: PeerId, channel_id: u8, data: &[u8]) -> bool {
        let Some(peer) = self.peers.get_mut(usize::from(peer_id)) else {
            return false;
        };
        if peer.state != PeerState::Connected
            || u32::from(channel_id) >= peer.channel_count
            || data.len() > ENET_MAX_PACKET_SIZE
            || peer.outgoing_data_bytes.saturating_add(data.len()) > ENET_MAX_OUTGOING_DATA_BYTES
        {
            return false;
        }
        let max_frag =
            (peer.mtu as usize).saturating_sub(HEADER_FULL_SIZE + CMD_SEND_FRAGMENT_SIZE);
        if max_frag == 0 {
            return false;
        }

        if data.len() > max_frag {
            let fragment_count = data.len().div_ceil(max_frag);
            if fragment_count as u32 > ENET_PROTOCOL_MAXIMUM_FRAGMENT_COUNT {
                return false;
            }
            let start_seq = peer.channels[usize::from(channel_id)]
                .outgoing_reliable_seq
                .wrapping_add(1);
            let total_len = data.len() as u32;
            let mut offset = 0usize;
            let mut frag_num = 0u32;
            while offset < data.len() {
                let chunk_len = (data.len() - offset).min(max_frag);
                let seq = peer.next_seq(channel_id);
                let mut cmd_payload = Vec::with_capacity(CMD_SEND_FRAGMENT_SIZE - CMD_HEADER_SIZE);
                cmd_payload.extend_from_slice(&start_seq.to_be_bytes());
                cmd_payload.extend_from_slice(&(chunk_len as u16).to_be_bytes());
                cmd_payload.extend_from_slice(&(fragment_count as u32).to_be_bytes());
                cmd_payload.extend_from_slice(&frag_num.to_be_bytes());
                cmd_payload.extend_from_slice(&total_len.to_be_bytes());
                cmd_payload.extend_from_slice(&(offset as u32).to_be_bytes());
                peer.outgoing_data.push_back(OutgoingCommand {
                    command_byte: CMD_SEND_FRAGMENT | CMD_FLAG_ACKNOWLEDGE,
                    channel_id,
                    reliable_seq: seq,
                    command_payload: cmd_payload,
                    data_payload: data[offset..offset + chunk_len].to_vec(),
                    send_attempts: 0,
                    sent_time: 0,
                    round_trip_timeout: 0,
                    is_data_packet: true,
                });
                offset += chunk_len;
                frag_num += 1;
            }
        } else {
            let seq = peer.next_seq(channel_id);
            let cmd_payload = (data.len() as u16).to_be_bytes().to_vec();
            peer.outgoing_data.push_back(OutgoingCommand {
                command_byte: CMD_SEND_RELIABLE | CMD_FLAG_ACKNOWLEDGE,
                channel_id,
                reliable_seq: seq,
                command_payload: cmd_payload,
                data_payload: data.to_vec(),
                send_attempts: 0,
                sent_time: 0,
                round_trip_timeout: 0,
                is_data_packet: true,
            });
        }
        peer.outgoing_data_bytes = peer.outgoing_data_bytes.saturating_add(data.len());
        true
    }

    pub fn disconnect(&mut self, peer_id: PeerId, data: u32) {
        let host_mtu = self.mtu;
        let immediate = self
            .peers
            .get_mut(usize::from(peer_id))
            .and_then(|peer| peer.queue_disconnect_now(data, host_mtu));
        if let Some((addr, pkt)) = immediate {
            let _ = self.socket.send_to(&pkt, addr);
        }
    }

    pub fn disconnect_later(&mut self, peer_id: PeerId, data: u32) {
        let host_mtu = self.mtu;
        let immediate = self
            .peers
            .get_mut(usize::from(peer_id))
            .and_then(|peer| peer.queue_disconnect_later(data, host_mtu));
        if let Some((addr, pkt)) = immediate {
            let _ = self.socket.send_to(&pkt, addr);
        }
    }

    pub fn flush(&mut self, now_ms: u32) {
        self.send_outgoing_commands(now_ms, false);
    }

    pub fn pop_event(&mut self) -> Option<EnetEvent> {
        self.drain_peer_dispatches();
        let ev = self.events.pop_front()?;
        if let EnetEvent::Receive { ref data, .. } = ev {
            self.queued_event_bytes = self.queued_event_bytes.saturating_sub(data.len());
        }
        Some(ev)
    }

    /// Runs one non-blocking service pass: send/timeout -> receive -> send ACKs -> dispatch.
    pub fn service(&mut self, now_ms: u32) -> Option<EnetEvent> {
        if let Some(ev) = self.pop_event() {
            return Some(ev);
        }
        self.send_outgoing_commands(now_ms, true);
        self.receive_incoming_commands(now_ms);
        self.send_outgoing_commands(now_ms, true);
        self.pop_event()
    }

    fn drain_peer_dispatches(&mut self) {
        let host_mtu = self.mtu;
        for slot in 0..self.peers.len() {
            let peer = &mut self.peers[slot];
            match peer.state {
                PeerState::ConnectionPending | PeerState::ConnectionSucceeded => {
                    peer.state = PeerState::Connected;
                    let data = peer.event_data;
                    self.events.push_back(EnetEvent::Connect {
                        peer_id: slot as PeerId,
                        data,
                    });
                }
                PeerState::Zombie => {
                    let data = peer.event_data;
                    peer.reset(host_mtu);
                    self.events.push_back(EnetEvent::Disconnect {
                        peer_id: slot as PeerId,
                        data,
                    });
                }
                PeerState::Connected => {
                    while let Some((_, next_data)) = peer.dispatched_packets.front() {
                        if self.queued_event_bytes.saturating_add(next_data.len())
                            > ENET_MAX_HOST_EVENT_BYTES
                        {
                            break;
                        }
                        let Some((channel_id, data)) = peer.dispatched_packets.pop_front() else {
                            break;
                        };
                        let data_len = data.len();
                        peer.total_waiting_data = peer.total_waiting_data.saturating_sub(data_len);
                        self.queued_event_bytes = self.queued_event_bytes.saturating_add(data_len);
                        self.events.push_back(EnetEvent::Receive {
                            peer_id: slot as PeerId,
                            channel_id,
                            data,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    fn receive_incoming_commands(&mut self, now_ms: u32) {
        for _ in 0..256 {
            let mut local_buf = std::mem::take(&mut self.recv_buf);
            let packet = match self.socket.recv_from(&mut local_buf) {
                Ok(Some((len, from))) => Some((len, from)),
                Ok(None) | Err(_) => None,
            };
            let Some((len, from)) = packet else {
                self.recv_buf = local_buf;
                break;
            };
            self.handle_datagram(&local_buf[..len], from, now_ms);
            self.recv_buf = local_buf;
            self.drain_peer_dispatches();
        }
    }

    fn handle_datagram(&mut self, datagram: &[u8], from: SocketAddrV4, now_ms: u32) {
        if datagram.len() < HEADER_SHORT_SIZE {
            return;
        }
        let raw_peer = u16::from_be_bytes([datagram[0], datagram[1]]);
        let session_id = ((raw_peer & HEADER_SESSION_MASK) >> HEADER_SESSION_SHIFT) as u8;
        let flags = raw_peer & HEADER_FLAG_MASK;
        let peer_id = raw_peer & !(HEADER_FLAG_MASK | HEADER_SESSION_MASK);

        if (flags & HEADER_FLAG_COMPRESSED) != 0 {
            return;
        }
        let has_sent_time = (flags & HEADER_FLAG_SENT_TIME) != 0;
        let header_size = if has_sent_time {
            HEADER_FULL_SIZE
        } else {
            HEADER_SHORT_SIZE
        };
        if datagram.len() < header_size {
            return;
        }
        let sent_time = if has_sent_time {
            u16::from_be_bytes([datagram[2], datagram[3]])
        } else {
            0
        };

        let mut peer_slot: Option<usize> = if peer_id == ENET_PROTOCOL_MAXIMUM_PEER_ID {
            None
        } else {
            let slot = usize::from(peer_id);
            let Some(peer) = self.peers.get(slot) else {
                return;
            };
            if matches!(peer.state, PeerState::Disconnected | PeerState::Zombie) {
                return;
            }
            if peer.address != from {
                return;
            }
            if peer.outgoing_peer_id < ENET_PROTOCOL_MAXIMUM_PEER_ID
                && session_id != peer.incoming_session_id
            {
                return;
            }
            Some(slot)
        };

        let mut offset = header_size;
        let mut cmd_count = 0usize;
        while offset < datagram.len() {
            if cmd_count >= ENET_MAX_PACKET_COMMANDS {
                break;
            }
            cmd_count += 1;
            if offset + CMD_HEADER_SIZE > datagram.len() {
                break;
            }
            let cmd_byte = datagram[offset];
            let channel_id = datagram[offset + 1];
            let reliable_seq = u16::from_be_bytes([datagram[offset + 2], datagram[offset + 3]]);
            let cmd_num = cmd_byte & CMD_MASK;
            if cmd_num >= CMD_COUNT {
                break;
            }
            let cmd_size = COMMAND_SIZES[usize::from(cmd_num)];
            if cmd_size == 0 || offset + cmd_size > datagram.len() {
                break;
            }
            let cmd_bytes = &datagram[offset..offset + cmd_size];
            offset += cmd_size;

            let ok = if cmd_num == CMD_CONNECT {
                if peer_slot.is_some() {
                    false
                } else if let Some(slot) = self.handle_connect(from, cmd_bytes) {
                    peer_slot = Some(slot);
                    true
                } else {
                    false
                }
            } else {
                let Some(slot) = peer_slot else {
                    break;
                };
                match cmd_num {
                    CMD_ACKNOWLEDGE => self.handle_acknowledge(slot, channel_id, cmd_bytes, now_ms),
                    CMD_VERIFY_CONNECT => self.handle_verify_connect(slot, cmd_bytes),
                    CMD_DISCONNECT => self.handle_disconnect(slot, cmd_byte, cmd_bytes),
                    CMD_PING => self.handle_ping(slot),
                    CMD_SEND_RELIABLE => self.handle_send_reliable(
                        slot,
                        channel_id,
                        reliable_seq,
                        cmd_bytes,
                        datagram,
                        &mut offset,
                    ),
                    CMD_SEND_FRAGMENT => self.handle_send_fragment(
                        slot,
                        channel_id,
                        cmd_bytes,
                        datagram,
                        &mut offset,
                    ),
                    CMD_SEND_UNRELIABLE | CMD_SEND_UNSEQUENCED | CMD_SEND_UNRELIABLE_FRAGMENT => {
                        // Advance past inline dataLength bytes so multi-command datagrams stay aligned.
                        let data_len =
                            usize::from(u16::from_be_bytes([cmd_bytes[6], cmd_bytes[7]]));
                        if offset + data_len > datagram.len() {
                            false
                        } else {
                            offset += data_len;
                            true
                        }
                    }
                    CMD_BANDWIDTH_LIMIT => self.handle_bandwidth_limit(slot),
                    CMD_THROTTLE_CONFIGURE => self.handle_throttle_configure(slot, cmd_bytes),
                    _ => false,
                }
            };

            if !ok {
                break;
            }

            // Queue ACK for any command with FLAG_ACKNOWLEDGE in valid peer states
            // (`protocol.c:1194-1221`). Note CONNECT is never ACKed because peer enters
            // `AcknowledgingConnect`.
            if let Some(slot) = peer_slot
                && (cmd_byte & CMD_FLAG_ACKNOWLEDGE) != 0
            {
                if !has_sent_time {
                    break;
                }
                let peer = &mut self.peers[slot];
                let should_ack = match peer.state {
                    PeerState::Disconnecting
                    | PeerState::AcknowledgingConnect
                    | PeerState::Disconnected
                    | PeerState::Zombie => false,
                    PeerState::AcknowledgingDisconnect => cmd_num == CMD_DISCONNECT,
                    _ => true,
                };
                if should_ack
                    && peer.acknowledgements.len() < ENET_MAX_PENDING_ACKS
                    && ack_within_window(peer, channel_id, reliable_seq)
                {
                    peer.acknowledgements.push_back(PendingAck {
                        command_byte: cmd_byte,
                        channel_id,
                        reliable_seq,
                        sent_time,
                    });
                }
            }
        }
    }

    fn handle_connect(&mut self, from: SocketAddrV4, cmd: &[u8]) -> Option<usize> {
        let outgoing_peer_id = u16::from_be_bytes([cmd[4], cmd[5]]);
        let cmd_in_sess = cmd[6];
        let cmd_out_sess = cmd[7];
        let mtu = u32::from_be_bytes([cmd[8], cmd[9], cmd[10], cmd[11]])
            .clamp(ENET_PROTOCOL_MINIMUM_MTU, ENET_PROTOCOL_MAXIMUM_MTU);
        let cmd_window = u32::from_be_bytes([cmd[12], cmd[13], cmd[14], cmd[15]]).clamp(
            ENET_PROTOCOL_MINIMUM_WINDOW_SIZE,
            ENET_PROTOCOL_MAXIMUM_WINDOW_SIZE,
        );
        let channel_count = u32::from_be_bytes([cmd[16], cmd[17], cmd[18], cmd[19]]);
        if !(ENET_PROTOCOL_MINIMUM_CHANNEL_COUNT..=ENET_PROTOCOL_MAXIMUM_CHANNEL_COUNT)
            .contains(&channel_count)
        {
            return None;
        }
        let throttle_interval = u32::from_be_bytes([cmd[28], cmd[29], cmd[30], cmd[31]]);
        let throttle_accel = u32::from_be_bytes([cmd[32], cmd[33], cmd[34], cmd[35]]);
        let throttle_decel = u32::from_be_bytes([cmd[36], cmd[37], cmd[38], cmd[39]]);
        let connect_id = u32::from_ne_bytes([cmd[40], cmd[41], cmd[42], cmd[43]]);
        let event_data = u32::from_be_bytes([cmd[44], cmd[45], cmd[46], cmd[47]]);

        // Suppress duplicate CONNECT matching an active peer's (addr, connect_id) (`protocol.c:320-325`).
        let mut free_slot = None;
        for (i, peer) in self.peers.iter().enumerate() {
            if peer.state == PeerState::Disconnected {
                if free_slot.is_none() {
                    free_slot = Some(i);
                }
            } else if peer.state != PeerState::Connecting
                && peer.address == from
                && peer.connect_id == connect_id
            {
                return None;
            }
        }
        let slot = free_slot?;
        let ch_count = channel_count.min(self.channel_limit);
        let host_mtu = self.mtu;
        let peer = &mut self.peers[slot];
        peer.reset(host_mtu);
        peer.state = PeerState::AcknowledgingConnect;
        peer.connect_id = connect_id;
        peer.address = from;
        peer.mtu = host_mtu.min(mtu);
        peer.outgoing_peer_id = outgoing_peer_id;
        peer.window_size = ENET_PROTOCOL_MAXIMUM_WINDOW_SIZE;
        peer.channel_count = ch_count;
        peer.channels = vec![ReliableChannel::default(); ch_count as usize];
        peer.packet_throttle_interval = throttle_interval;
        peer.packet_throttle_acceleration = throttle_accel;
        peer.packet_throttle_deceleration = throttle_decel;
        peer.event_data = event_data;

        // Exact session-ID cross-assignment (`protocol.c:352-362`).
        let mut in_sess = if cmd_in_sess == 0xFF {
            peer.outgoing_session_id
        } else {
            cmd_in_sess
        };
        in_sess = in_sess.wrapping_add(1) & 3;
        if in_sess == peer.outgoing_session_id {
            in_sess = in_sess.wrapping_add(1) & 3;
        }
        peer.outgoing_session_id = in_sess;

        let mut out_sess = if cmd_out_sess == 0xFF {
            peer.incoming_session_id
        } else {
            cmd_out_sess
        };
        out_sess = out_sess.wrapping_add(1) & 3;
        if out_sess == peer.incoming_session_id {
            out_sess = out_sess.wrapping_add(1) & 3;
        }
        peer.incoming_session_id = out_sess;

        let mut verify = Vec::with_capacity(CMD_VERIFY_CONNECT_SIZE - CMD_HEADER_SIZE);
        verify.extend_from_slice(&peer.incoming_peer_id.to_be_bytes());
        verify.push(in_sess);
        verify.push(out_sess);
        verify.extend_from_slice(&peer.mtu.to_be_bytes());
        verify.extend_from_slice(&cmd_window.to_be_bytes());
        verify.extend_from_slice(&ch_count.to_be_bytes());
        verify.extend_from_slice(&0u32.to_be_bytes()); // incomingBandwidth
        verify.extend_from_slice(&0u32.to_be_bytes()); // outgoingBandwidth
        verify.extend_from_slice(&throttle_interval.to_be_bytes());
        verify.extend_from_slice(&throttle_accel.to_be_bytes());
        verify.extend_from_slice(&throttle_decel.to_be_bytes());
        verify.extend_from_slice(&connect_id.to_ne_bytes());

        peer.queue_control(
            CMD_VERIFY_CONNECT | CMD_FLAG_ACKNOWLEDGE,
            CONTROL_CHANNEL_ID,
            verify,
        );
        Some(slot)
    }

    fn handle_verify_connect(&mut self, slot: usize, cmd: &[u8]) -> bool {
        let peer = &mut self.peers[slot];
        if peer.state != PeerState::Connecting {
            return true;
        }
        let outgoing_peer_id = u16::from_be_bytes([cmd[4], cmd[5]]);
        let in_sess = cmd[6];
        let out_sess = cmd[7];
        let mtu = u32::from_be_bytes([cmd[8], cmd[9], cmd[10], cmd[11]])
            .clamp(ENET_PROTOCOL_MINIMUM_MTU, ENET_PROTOCOL_MAXIMUM_MTU);
        let window_size = u32::from_be_bytes([cmd[12], cmd[13], cmd[14], cmd[15]]).clamp(
            ENET_PROTOCOL_MINIMUM_WINDOW_SIZE,
            ENET_PROTOCOL_MAXIMUM_WINDOW_SIZE,
        );
        let channel_count = u32::from_be_bytes([cmd[16], cmd[17], cmd[18], cmd[19]]);
        let throttle_interval = u32::from_be_bytes([cmd[28], cmd[29], cmd[30], cmd[31]]);
        let throttle_accel = u32::from_be_bytes([cmd[32], cmd[33], cmd[34], cmd[35]]);
        let throttle_decel = u32::from_be_bytes([cmd[36], cmd[37], cmd[38], cmd[39]]);
        let connect_id = u32::from_ne_bytes([cmd[40], cmd[41], cmd[42], cmd[43]]);

        if !(ENET_PROTOCOL_MINIMUM_CHANNEL_COUNT..=ENET_PROTOCOL_MAXIMUM_CHANNEL_COUNT)
            .contains(&channel_count)
            || outgoing_peer_id >= ENET_PROTOCOL_MAXIMUM_PEER_ID
            || in_sess > 3
            || out_sess > 3
            || throttle_interval != peer.packet_throttle_interval
            || throttle_accel != peer.packet_throttle_acceleration
            || throttle_decel != peer.packet_throttle_deceleration
            || connect_id != peer.connect_id
        {
            peer.event_data = 0;
            peer.state = PeerState::Zombie;
            return false;
        }

        remove_sent_reliable(peer, 1, CONTROL_CHANNEL_ID);
        if channel_count < peer.channel_count {
            peer.channel_count = channel_count;
            peer.channels.truncate(channel_count as usize);
        }
        peer.outgoing_peer_id = outgoing_peer_id;
        peer.incoming_session_id = in_sess;
        peer.outgoing_session_id = out_sess;
        peer.mtu = peer.mtu.min(mtu);
        peer.window_size = peer.window_size.min(window_size);
        peer.state = PeerState::ConnectionSucceeded;
        true
    }

    fn handle_acknowledge(&mut self, slot: usize, channel_id: u8, cmd: &[u8], now_ms: u32) -> bool {
        let peer = &mut self.peers[slot];
        if matches!(peer.state, PeerState::Disconnected | PeerState::Zombie) {
            return true;
        }
        let received_seq = u16::from_be_bytes([cmd[4], cmd[5]]);
        let sent_low = u16::from_be_bytes([cmd[6], cmd[7]]);
        let mut received_sent_time = u32::from(sent_low) | (now_ms & 0xFFFF_0000);
        if (received_sent_time & 0x8000) > (now_ms & 0x8000) {
            received_sent_time = received_sent_time.wrapping_sub(0x1_0000);
        }
        if enet_time_less(now_ms, received_sent_time) {
            return true;
        }
        let rtt = enet_time_difference(now_ms, received_sent_time).max(1);
        if peer.last_receive_time > 0 {
            peer.round_trip_time_variance -= peer.round_trip_time_variance / 4;
            if rtt >= peer.round_trip_time {
                let diff = rtt - peer.round_trip_time;
                peer.round_trip_time_variance += diff / 4;
                peer.round_trip_time += diff / 8;
            } else {
                let diff = peer.round_trip_time - rtt;
                peer.round_trip_time_variance += diff / 4;
                peer.round_trip_time -= diff / 8;
            }
        } else {
            peer.round_trip_time = rtt;
            peer.round_trip_time_variance = rtt.div_ceil(2);
        }
        peer.last_receive_time = now_ms.max(1);
        peer.earliest_timeout = 0;

        let acked_cmd = remove_sent_reliable(peer, received_seq, channel_id);
        match peer.state {
            PeerState::AcknowledgingConnect => {
                if acked_cmd != CMD_VERIFY_CONNECT {
                    return false;
                }
                peer.state = PeerState::ConnectionPending;
            }
            PeerState::Disconnecting => {
                if acked_cmd != CMD_DISCONNECT {
                    return false;
                }
                peer.event_data = 0;
                peer.state = PeerState::Zombie;
            }
            PeerState::DisconnectLater if !peer.has_outgoing_commands() => {
                let data = peer.event_data;
                let _ = peer.queue_disconnect_now(data, self.mtu);
            }
            _ => {}
        }
        true
    }

    fn handle_disconnect(&mut self, slot: usize, cmd_byte: u8, cmd: &[u8]) -> bool {
        let peer = &mut self.peers[slot];
        if matches!(
            peer.state,
            PeerState::Disconnected | PeerState::Zombie | PeerState::AcknowledgingDisconnect
        ) {
            return true;
        }
        let data = u32::from_be_bytes([cmd[4], cmd[5], cmd[6], cmd[7]]);
        let host_mtu = self.mtu;
        peer.reset_queues();
        match peer.state {
            PeerState::ConnectionSucceeded | PeerState::Disconnecting | PeerState::Connecting => {
                peer.event_data = data;
                peer.state = PeerState::Zombie;
            }
            PeerState::Connected | PeerState::DisconnectLater => {
                peer.event_data = data;
                if (cmd_byte & CMD_FLAG_ACKNOWLEDGE) != 0 {
                    peer.state = PeerState::AcknowledgingDisconnect;
                } else {
                    peer.state = PeerState::Zombie;
                }
            }
            _ => {
                peer.reset(host_mtu);
            }
        }
        true
    }

    fn handle_ping(&self, slot: usize) -> bool {
        matches!(
            self.peers[slot].state,
            PeerState::Connected | PeerState::DisconnectLater
        )
    }

    fn handle_bandwidth_limit(&self, slot: usize) -> bool {
        matches!(
            self.peers[slot].state,
            PeerState::Connected | PeerState::DisconnectLater
        )
    }

    fn handle_throttle_configure(&mut self, slot: usize, cmd: &[u8]) -> bool {
        let peer = &mut self.peers[slot];
        if !matches!(
            peer.state,
            PeerState::Connected | PeerState::DisconnectLater
        ) {
            return false;
        }
        peer.packet_throttle_interval = u32::from_be_bytes([cmd[4], cmd[5], cmd[6], cmd[7]]);
        peer.packet_throttle_acceleration = u32::from_be_bytes([cmd[8], cmd[9], cmd[10], cmd[11]]);
        peer.packet_throttle_deceleration =
            u32::from_be_bytes([cmd[12], cmd[13], cmd[14], cmd[15]]);
        true
    }

    fn handle_send_reliable(
        &mut self,
        slot: usize,
        channel_id: u8,
        reliable_seq: u16,
        cmd: &[u8],
        datagram: &[u8],
        offset: &mut usize,
    ) -> bool {
        let peer = &mut self.peers[slot];
        if u32::from(channel_id) >= peer.channel_count
            || !matches!(
                peer.state,
                PeerState::Connected | PeerState::DisconnectLater
            )
        {
            return false;
        }
        let data_len = usize::from(u16::from_be_bytes([cmd[4], cmd[5]]));
        if data_len > ENET_MAX_PACKET_SIZE || *offset + data_len > datagram.len() {
            return false;
        }
        let payload = &datagram[*offset..*offset + data_len];
        *offset += data_len;

        if peer.state == PeerState::DisconnectLater {
            return true;
        }
        let ch = &mut peer.channels[usize::from(channel_id)];
        if !seq_in_accept_window(reliable_seq, ch.incoming_reliable_seq)
            || reliable_seq == ch.incoming_reliable_seq
        {
            // Duplicate / already-delivered: ignore payload, caller still ACKs it.
            return true;
        }
        if ch.incoming_reliable.contains_key(&reliable_seq) {
            return true;
        }
        if peer.total_waiting_data.saturating_add(data_len) > ENET_MAX_WAITING_DATA {
            return false;
        }
        peer.total_waiting_data += data_len;
        peer.channels[usize::from(channel_id)]
            .incoming_reliable
            .insert(
                reliable_seq,
                IncomingReliable {
                    data: payload.to_vec(),
                    fragment_count: 0,
                    fragments_remaining: 0,
                    base_frag_len: data_len,
                    received_bitmap: Vec::new(),
                    charged_bytes: data_len,
                },
            );
        dispatch_channel_reliable(peer, channel_id);
        true
    }

    fn handle_send_fragment(
        &mut self,
        slot: usize,
        channel_id: u8,
        cmd: &[u8],
        datagram: &[u8],
        offset: &mut usize,
    ) -> bool {
        let peer = &mut self.peers[slot];
        if u32::from(channel_id) >= peer.channel_count
            || !matches!(
                peer.state,
                PeerState::Connected | PeerState::DisconnectLater
            )
        {
            return false;
        }
        let start_seq = u16::from_be_bytes([cmd[4], cmd[5]]);
        let frag_len = usize::from(u16::from_be_bytes([cmd[6], cmd[7]]));
        let frag_count = u32::from_be_bytes([cmd[8], cmd[9], cmd[10], cmd[11]]);
        let frag_num = u32::from_be_bytes([cmd[12], cmd[13], cmd[14], cmd[15]]);
        let total_len = u32::from_be_bytes([cmd[16], cmd[17], cmd[18], cmd[19]]) as usize;
        let frag_offset = u32::from_be_bytes([cmd[20], cmd[21], cmd[22], cmd[23]]) as usize;

        if frag_len == 0 || frag_len > ENET_MAX_PACKET_SIZE || *offset + frag_len > datagram.len() {
            return false;
        }
        let payload = &datagram[*offset..*offset + frag_len];
        *offset += frag_len;

        if peer.state == PeerState::DisconnectLater {
            return true;
        }
        if frag_count == 0
            || frag_count > ENET_MAX_SAFE_FRAGMENT_COUNT
            || frag_num >= frag_count
            || total_len > ENET_MAX_PACKET_SIZE
            || total_len < frag_count as usize
            || frag_offset >= total_len
            || frag_len > total_len - frag_offset
        {
            return false;
        }

        // Enforce ENet's non-overlapping uniform-chunk fragment geometry before allocating.
        let max_frag_limit = ENET_PROTOCOL_MAXIMUM_MTU as usize;
        let base_frag_len = if frag_count == 1 {
            if frag_offset != 0 || frag_len != total_len || frag_len > max_frag_limit {
                return false;
            }
            frag_len
        } else {
            let last_idx = frag_count - 1;
            if frag_num < last_idx {
                let Some(expected_off) = (frag_num as usize).checked_mul(frag_len) else {
                    return false;
                };
                let Some(min_total_excl) = (last_idx as usize).checked_mul(frag_len) else {
                    return false;
                };
                let Some(max_total_incl) = (frag_count as usize).checked_mul(frag_len) else {
                    return false;
                };
                if frag_len > max_frag_limit
                    || frag_offset != expected_off
                    || total_len <= min_total_excl
                    || total_len > max_total_incl
                {
                    return false;
                }
                frag_len
            } else {
                let prev_count = last_idx as usize;
                if frag_offset == 0
                    || !frag_offset.is_multiple_of(prev_count)
                    || frag_offset + frag_len != total_len
                {
                    return false;
                }
                let base = frag_offset / prev_count;
                if base == 0 || base > max_frag_limit || frag_len > base {
                    return false;
                }
                base
            }
        };

        let ch_idx = usize::from(channel_id);
        if !seq_in_accept_window(start_seq, peer.channels[ch_idx].incoming_reliable_seq)
            || start_seq == peer.channels[ch_idx].incoming_reliable_seq
        {
            return true;
        }

        let entry = match peer.channels[ch_idx].incoming_reliable.entry(start_seq) {
            std::collections::btree_map::Entry::Occupied(occ) => {
                let existing = occ.into_mut();
                if existing.fragment_count != frag_count
                    || existing.data.len() != total_len
                    || existing.base_frag_len != base_frag_len
                {
                    return false;
                }
                existing
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                let words = (frag_count as usize).div_ceil(32);
                let charged_bytes = total_len.saturating_add(words.saturating_mul(4));
                if peer.total_waiting_data.saturating_add(charged_bytes) > ENET_MAX_WAITING_DATA {
                    return false;
                }
                peer.total_waiting_data += charged_bytes;
                vac.insert(IncomingReliable {
                    data: vec![0u8; total_len],
                    fragment_count: frag_count,
                    fragments_remaining: frag_count,
                    base_frag_len,
                    received_bitmap: vec![0u32; words],
                    charged_bytes,
                })
            }
        };

        let word = (frag_num / 32) as usize;
        let bit = 1u32 << (frag_num % 32);
        if (entry.received_bitmap[word] & bit) == 0 {
            entry.received_bitmap[word] |= bit;
            entry.fragments_remaining -= 1;
            entry.data[frag_offset..frag_offset + frag_len].copy_from_slice(payload);
            if entry.fragments_remaining == 0 {
                dispatch_channel_reliable(peer, channel_id);
            }
        }
        true
    }

    fn send_outgoing_commands(&mut self, now_ms: u32, check_timeouts: bool) {
        let peer_count = self.peers.len();
        for slot in 0..peer_count {
            loop {
                let peer = &mut self.peers[slot];
                if matches!(peer.state, PeerState::Disconnected | PeerState::Zombie) {
                    break;
                }

                if check_timeouts
                    && !peer.sent_reliable.is_empty()
                    && enet_time_greater_equal(now_ms, peer.next_timeout)
                    && check_peer_timeouts(peer, now_ms)
                {
                    break;
                }

                let mtu = peer.mtu as usize;
                let mut body = Vec::with_capacity(mtu);
                let mut cmd_count = 0usize;
                let mut header_flags = 0u16;
                let mut continue_sending = false;

                // 1. Acknowledgements
                while peer.acknowledgements.front().is_some() {
                    if cmd_count >= ENET_MAX_PACKET_COMMANDS
                        || HEADER_FULL_SIZE + body.len() + CMD_ACK_SIZE > mtu
                    {
                        continue_sending = true;
                        break;
                    }
                    let Some(ack) = peer.acknowledgements.pop_front() else {
                        break;
                    };
                    body.push(CMD_ACKNOWLEDGE);
                    body.push(ack.channel_id);
                    body.extend_from_slice(&ack.reliable_seq.to_be_bytes());
                    body.extend_from_slice(&ack.reliable_seq.to_be_bytes());
                    body.extend_from_slice(&ack.sent_time.to_be_bytes());
                    cmd_count += 1;
                    if (ack.command_byte & CMD_MASK) == CMD_DISCONNECT {
                        peer.state = PeerState::Zombie;
                    }
                }

                // 2. Ping keepalive if completely idle
                if peer.outgoing_control.is_empty()
                    && peer.outgoing_data.is_empty()
                    && peer.sent_reliable.is_empty()
                    && peer.state == PeerState::Connected
                    && enet_time_difference(now_ms, peer.last_receive_time)
                        >= ENET_PEER_PING_INTERVAL
                    && HEADER_FULL_SIZE + body.len() + CMD_PING_SIZE <= mtu
                {
                    peer.queue_control(
                        CMD_PING | CMD_FLAG_ACKNOWLEDGE,
                        CONTROL_CHANNEL_ID,
                        Vec::new(),
                    );
                }

                // 3. Outgoing control commands, then reliable data commands
                let max_in_transit = peer.window_size.max(peer.mtu);
                for is_data in [false, true] {
                    loop {
                        let queue = if is_data {
                            &mut peer.outgoing_data
                        } else {
                            &mut peer.outgoing_control
                        };
                        let Some(front) = queue.front() else {
                            break;
                        };
                        if is_data
                            && peer.reliable_data_in_transit + front.data_payload.len() as u32
                                > max_in_transit
                        {
                            break;
                        }
                        let wire_len = CMD_HEADER_SIZE
                            + front.command_payload.len()
                            + front.data_payload.len();
                        if cmd_count >= ENET_MAX_PACKET_COMMANDS
                            || HEADER_FULL_SIZE + body.len() + wire_len > mtu
                        {
                            continue_sending = true;
                            break;
                        }
                        let Some(mut cmd) = queue.pop_front() else {
                            break;
                        };
                        if is_data {
                            peer.outgoing_data_bytes = peer
                                .outgoing_data_bytes
                                .saturating_sub(cmd.data_payload.len());
                        }
                        body.push(cmd.command_byte);
                        body.push(cmd.channel_id);
                        body.extend_from_slice(&cmd.reliable_seq.to_be_bytes());
                        body.extend_from_slice(&cmd.command_payload);
                        body.extend_from_slice(&cmd.data_payload);
                        cmd_count += 1;

                        if (cmd.command_byte & CMD_FLAG_ACKNOWLEDGE) != 0 {
                            cmd.send_attempts += 1;
                            if cmd.round_trip_timeout == 0 {
                                cmd.round_trip_timeout = (peer.round_trip_time
                                    + 4 * peer.round_trip_time_variance)
                                    .max(ENET_PEER_MIN_RTO_MS);
                            }
                            cmd.sent_time = now_ms;
                            if peer.sent_reliable.is_empty() {
                                peer.next_timeout = now_ms.wrapping_add(cmd.round_trip_timeout);
                            }
                            peer.reliable_data_in_transit += cmd.data_payload.len() as u32;
                            peer.sent_reliable.push_back(cmd);
                            header_flags |= HEADER_FLAG_SENT_TIME;
                        }
                    }
                }

                if peer.state == PeerState::DisconnectLater && !peer.has_outgoing_commands() {
                    let data = peer.event_data;
                    let _ = peer.queue_disconnect_now(data, self.mtu);
                    continue_sending = true;
                }

                if cmd_count == 0 {
                    break;
                }

                if peer.outgoing_peer_id < ENET_PROTOCOL_MAXIMUM_PEER_ID {
                    header_flags |= u16::from(peer.outgoing_session_id) << HEADER_SESSION_SHIFT;
                }
                let peer_word = peer.outgoing_peer_id | header_flags;
                let has_sent_time = (header_flags & HEADER_FLAG_SENT_TIME) != 0;
                let mut packet = Vec::with_capacity(HEADER_FULL_SIZE + body.len());
                packet.extend_from_slice(&peer_word.to_be_bytes());
                if has_sent_time {
                    packet.extend_from_slice(&((now_ms & 0xFFFF) as u16).to_be_bytes());
                }
                packet.extend_from_slice(&body);
                let addr = peer.address;
                let _ = self.socket.send_to(&packet, addr);

                if !continue_sending {
                    break;
                }
            }
        }
    }
}

fn seq_in_accept_window(seq: u16, incoming_seq: u16) -> bool {
    let mut seq_win = seq / ENET_PEER_RELIABLE_WINDOW_SIZE;
    let cur_win = incoming_seq / ENET_PEER_RELIABLE_WINDOW_SIZE;
    if seq < incoming_seq {
        seq_win += ENET_PEER_RELIABLE_WINDOWS;
    }
    seq_win >= cur_win && seq_win < cur_win + ENET_PEER_FREE_RELIABLE_WINDOWS - 1
}

fn ack_within_window(peer: &EnetPeer, channel_id: u8, reliable_seq: u16) -> bool {
    if u32::from(channel_id) >= peer.channel_count {
        return true;
    }
    let ch = &peer.channels[usize::from(channel_id)];
    let mut rel_win = reliable_seq / ENET_PEER_RELIABLE_WINDOW_SIZE;
    let cur_win = ch.incoming_reliable_seq / ENET_PEER_RELIABLE_WINDOW_SIZE;
    if reliable_seq < ch.incoming_reliable_seq {
        rel_win += ENET_PEER_RELIABLE_WINDOWS;
    }
    !(rel_win >= cur_win + ENET_PEER_FREE_RELIABLE_WINDOWS - 1
        && rel_win <= cur_win + ENET_PEER_FREE_RELIABLE_WINDOWS)
}

fn dispatch_channel_reliable(peer: &mut EnetPeer, channel_id: u8) {
    let ch_idx = usize::from(channel_id);
    loop {
        let next_seq = peer.channels[ch_idx].incoming_reliable_seq.wrapping_add(1);
        let ready = peer.channels[ch_idx]
            .incoming_reliable
            .get(&next_seq)
            .is_some_and(|e| e.fragments_remaining == 0);
        if !ready {
            break;
        }
        let Some(entry) = peer.channels[ch_idx].incoming_reliable.remove(&next_seq) else {
            break;
        };
        let bitmap_bytes = entry.charged_bytes.saturating_sub(entry.data.len());
        peer.total_waiting_data = peer.total_waiting_data.saturating_sub(bitmap_bytes);
        peer.channels[ch_idx].incoming_reliable_seq = next_seq;
        if entry.fragment_count > 1 {
            for offset in 1..entry.fragment_count {
                let covered = next_seq.wrapping_add(offset as u16);
                if let Some(stale) = peer.channels[ch_idx].incoming_reliable.remove(&covered) {
                    peer.total_waiting_data =
                        peer.total_waiting_data.saturating_sub(stale.charged_bytes);
                }
            }
            peer.channels[ch_idx].incoming_reliable_seq = peer.channels[ch_idx]
                .incoming_reliable_seq
                .wrapping_add((entry.fragment_count - 1) as u16);
        }
        peer.dispatched_packets.push_back((channel_id, entry.data));
    }
}

fn remove_sent_reliable(peer: &mut EnetPeer, reliable_seq: u16, channel_id: u8) -> u8 {
    if let Some(pos) = peer
        .sent_reliable
        .iter()
        .position(|c| c.reliable_seq == reliable_seq && c.channel_id == channel_id)
        && let Some(cmd) = peer.sent_reliable.remove(pos)
    {
        peer.reliable_data_in_transit = peer
            .reliable_data_in_transit
            .saturating_sub(cmd.data_payload.len() as u32);
        if let Some(front) = peer.sent_reliable.front() {
            peer.next_timeout = front.sent_time.wrapping_add(front.round_trip_timeout);
        }
        return cmd.command_byte & CMD_MASK;
    }
    // Check requeued reliable commands (`protocol.c:239-246`).
    for is_data in [false, true] {
        let queue = if is_data {
            &mut peer.outgoing_data
        } else {
            &mut peer.outgoing_control
        };
        if let Some(pos) = queue.iter().position(|c| {
            (c.command_byte & CMD_FLAG_ACKNOWLEDGE) != 0
                && c.send_attempts >= 1
                && c.reliable_seq == reliable_seq
                && c.channel_id == channel_id
        }) && let Some(cmd) = queue.remove(pos)
        {
            if is_data {
                peer.outgoing_data_bytes = peer
                    .outgoing_data_bytes
                    .saturating_sub(cmd.data_payload.len());
            }
            return cmd.command_byte & CMD_MASK;
        }
    }
    CMD_NONE
}

fn check_peer_timeouts(peer: &mut EnetPeer, now_ms: u32) -> bool {
    let mut timed_out = Vec::new();
    let mut idx = 0;
    while idx < peer.sent_reliable.len() {
        let elapsed = enet_time_difference(now_ms, peer.sent_reliable[idx].sent_time);
        if elapsed < peer.sent_reliable[idx].round_trip_timeout {
            idx += 1;
            continue;
        }
        let sent_time = peer.sent_reliable[idx].sent_time;
        let attempts = peer.sent_reliable[idx].send_attempts;
        if peer.earliest_timeout == 0 || enet_time_less(sent_time, peer.earliest_timeout) {
            peer.earliest_timeout = sent_time;
        }
        let since_earliest = enet_time_difference(now_ms, peer.earliest_timeout);
        let shift = attempts.saturating_sub(1).min(30);
        if since_earliest >= ENET_PEER_TIMEOUT_MAXIMUM
            || ((1u32 << shift) >= ENET_PEER_TIMEOUT_LIMIT
                && since_earliest >= ENET_PEER_TIMEOUT_MINIMUM)
        {
            peer.event_data = 0;
            peer.state = PeerState::Zombie;
            return true;
        }
        let Some(mut cmd) = peer.sent_reliable.remove(idx) else {
            break;
        };
        cmd.round_trip_timeout = cmd.round_trip_timeout.saturating_mul(2);
        peer.reliable_data_in_transit = peer
            .reliable_data_in_transit
            .saturating_sub(cmd.data_payload.len() as u32);
        timed_out.push(cmd);
    }
    for cmd in timed_out.into_iter().rev() {
        if cmd.is_data_packet {
            peer.outgoing_data_bytes = peer
                .outgoing_data_bytes
                .saturating_add(cmd.data_payload.len());
            peer.outgoing_data.push_front(cmd);
        } else {
            peer.outgoing_control.push_front(cmd);
        }
    }
    if let Some(front) = peer.sent_reliable.front() {
        peer.next_timeout = front.sent_time.wrapping_add(front.round_trip_timeout);
    }
    false
}

#[cfg(test)]
pub(crate) mod mock {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    pub struct MockBusState {
        pub queues: BTreeMap<SocketAddrV4, VecDeque<(SocketAddrV4, Vec<u8>)>>,
        pub drop_every_n: usize,
        pub duplicate_every_n: usize,
        pub reverse_burst: bool,
        pub sent_count: usize,
    }

    #[derive(Clone)]
    pub struct MockSocket {
        addr: SocketAddrV4,
        bus: Rc<RefCell<MockBusState>>,
    }

    impl MockSocket {
        pub fn bind(bus: &Rc<RefCell<MockBusState>>, port: u16) -> Self {
            let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
            bus.borrow_mut().queues.entry(addr).or_default();
            Self {
                addr,
                bus: Rc::clone(bus),
            }
        }
    }

    impl PacketSocket for MockSocket {
        fn local_addr(&self) -> io::Result<SocketAddrV4> {
            Ok(self.addr)
        }

        fn send_to(&mut self, buf: &[u8], dst: SocketAddrV4) -> io::Result<usize> {
            let mut bus = self.bus.borrow_mut();
            bus.sent_count += 1;
            let n = bus.sent_count;
            if bus.drop_every_n > 0 && n.is_multiple_of(bus.drop_every_n) {
                return Ok(buf.len());
            }
            let deliver =
                |queues: &mut BTreeMap<SocketAddrV4, VecDeque<(SocketAddrV4, Vec<u8>)>>,
                 target: SocketAddrV4,
                 from: SocketAddrV4,
                 data: &[u8],
                 dup: bool,
                 rev: bool| {
                    if let Some(q) = queues.get_mut(&target) {
                        if rev {
                            q.push_front((from, data.to_vec()));
                        } else {
                            q.push_back((from, data.to_vec()));
                        }
                        if dup {
                            q.push_back((from, data.to_vec()));
                        }
                    }
                };
            let dup = bus.duplicate_every_n > 0 && n.is_multiple_of(bus.duplicate_every_n);
            let rev = bus.reverse_burst;
            if *dst.ip() == Ipv4Addr::BROADCAST {
                let targets: Vec<SocketAddrV4> = bus
                    .queues
                    .keys()
                    .copied()
                    .filter(|a| a.port() == dst.port() && *a != self.addr)
                    .collect();
                for t in targets {
                    deliver(&mut bus.queues, t, self.addr, buf, dup, rev);
                }
            } else {
                deliver(&mut bus.queues, dst, self.addr, buf, dup, rev);
            }
            Ok(buf.len())
        }

        fn recv_from(&mut self, buf: &mut [u8]) -> io::Result<Option<(usize, SocketAddrV4)>> {
            let mut bus = self.bus.borrow_mut();
            let Some(q) = bus.queues.get_mut(&self.addr) else {
                return Ok(None);
            };
            let Some((from, data)) = q.pop_front() else {
                return Ok(None);
            };
            let len = data.len().min(buf.len());
            buf[..len].copy_from_slice(&data[..len]);
            Ok(Some((len, from)))
        }

        fn set_broadcast(&mut self, _broadcast: bool) -> io::Result<()> {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::mock::{MockBusState, MockSocket};
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    fn pump_pair(
        host: &mut EnetHost<MockSocket>,
        client: &mut EnetHost<MockSocket>,
        now_ms: &mut u32,
        steps: usize,
        step_ms: u32,
    ) -> (Vec<EnetEvent>, Vec<EnetEvent>) {
        let mut h_events = Vec::new();
        let mut c_events = Vec::new();
        for _ in 0..steps {
            *now_ms = now_ms.wrapping_add(step_ms);
            while let Some(e) = host.service(*now_ms) {
                h_events.push(e);
            }
            while let Some(e) = client.service(*now_ms) {
                c_events.push(e);
            }
        }
        (h_events, c_events)
    }

    #[test]
    fn handshake_small_and_fragmented_reliable_roundtrip() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = EnetHost::new(MockSocket::bind(&bus, 27877), 32, 1, 100);
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40001), 1, 1, 200);

        let magic = 0x0147_4E4Bu32;
        let c_peer = client
            .connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877), 1, magic)
            .unwrap();
        let mut now = 10u32;
        let (h_ev, c_ev) = pump_pair(&mut host, &mut client, &mut now, 10, 10);
        assert_eq!(
            h_ev,
            vec![EnetEvent::Connect {
                peer_id: 0,
                data: magic,
            }]
        );
        assert_eq!(
            c_ev,
            vec![EnetEvent::Connect {
                peer_id: c_peer,
                data: 0,
            }]
        );

        let small = b"hello enet".to_vec();
        let large: Vec<u8> = (0..5000u32)
            .map(|i| (i.wrapping_mul(37) & 0xFF) as u8)
            .collect();
        assert!(client.send_reliable(c_peer, 0, &small));
        assert!(client.send_reliable(c_peer, 0, &large));
        assert!(host.send_reliable(0, 0, &large));

        let (h_ev, c_ev) = pump_pair(&mut host, &mut client, &mut now, 10, 10);
        assert_eq!(
            h_ev,
            vec![
                EnetEvent::Receive {
                    peer_id: 0,
                    channel_id: 0,
                    data: small,
                },
                EnetEvent::Receive {
                    peer_id: 0,
                    channel_id: 0,
                    data: large.clone(),
                },
            ]
        );
        assert_eq!(
            c_ev,
            vec![EnetEvent::Receive {
                peer_id: c_peer,
                channel_id: 0,
                data: large,
            }]
        );

        // Graceful disconnect_later drains final packet before disconnecting
        let bye = b"final".to_vec();
        assert!(client.send_reliable(c_peer, 0, &bye));
        client.disconnect_later(c_peer, 42);
        let (h_ev, c_ev) = pump_pair(&mut host, &mut client, &mut now, 15, 10);
        assert_eq!(
            h_ev,
            vec![
                EnetEvent::Receive {
                    peer_id: 0,
                    channel_id: 0,
                    data: bye,
                },
                EnetEvent::Disconnect {
                    peer_id: 0,
                    data: 42,
                },
            ]
        );
        assert_eq!(
            c_ev,
            vec![EnetEvent::Disconnect {
                peer_id: c_peer,
                data: 0,
            }]
        );
    }

    #[test]
    fn recovers_under_packet_loss_duplication_and_reordering() {
        let bus = Rc::new(RefCell::new(MockBusState {
            drop_every_n: 5,
            duplicate_every_n: 7,
            reverse_burst: true,
            ..Default::default()
        }));
        let mut host = EnetHost::new(MockSocket::bind(&bus, 27877), 32, 1, 7);
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40002), 1, 1, 9);

        let c_peer = client
            .connect(
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877),
                1,
                0x0147_4E4B,
            )
            .unwrap();
        let mut now = 100u32;
        let (mut h_all, mut c_all) = pump_pair(&mut host, &mut client, &mut now, 60, 100);
        assert!(h_all.iter().any(|e| matches!(e, EnetEvent::Connect { .. })));
        assert!(c_all.iter().any(|e| matches!(e, EnetEvent::Connect { .. })));

        let payloads: Vec<Vec<u8>> = (0..6u8)
            .map(|i| vec![i; if i % 2 == 0 { 2900 } else { 40 }])
            .collect();
        for p in &payloads {
            assert!(client.send_reliable(c_peer, 0, p));
        }

        h_all.clear();
        c_all.clear();
        let (h_ev, _) = pump_pair(&mut host, &mut client, &mut now, 200, 100);
        let received: Vec<Vec<u8>> = h_ev
            .into_iter()
            .filter_map(|e| match e {
                EnetEvent::Receive { data, .. } => Some(data),
                _ => None,
            })
            .collect();
        assert_eq!(received, payloads);
    }

    #[test]
    fn acks_incoming_bandwidth_limit_and_skips_unreliable_payload() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = EnetHost::new(MockSocket::bind(&bus, 27877), 32, 1, 11);
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40003), 1, 1, 22);
        let c_peer = client
            .connect(
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877),
                1,
                0x0147_4E4B,
            )
            .unwrap();
        let mut now = 10u32;
        pump_pair(&mut host, &mut client, &mut now, 10, 10);

        // Inject a synthetic C ENet datagram containing BANDWIDTH_LIMIT|ACK + SEND_UNRELIABLE(5B) + SEND_RELIABLE("ok")
        let peer_word = host.peers[0].incoming_peer_id
            | HEADER_FLAG_SENT_TIME
            | (u16::from(host.peers[0].incoming_session_id) << HEADER_SESSION_SHIFT);
        let mut raw = Vec::new();
        raw.extend_from_slice(&peer_word.to_be_bytes());
        raw.extend_from_slice(&(now as u16).to_be_bytes());
        // BANDWIDTH_LIMIT | ACK (ch 0xFF, seq 2)
        raw.push(CMD_BANDWIDTH_LIMIT | CMD_FLAG_ACKNOWLEDGE);
        raw.push(CONTROL_CHANNEL_ID);
        raw.extend_from_slice(&2u16.to_be_bytes());
        raw.extend_from_slice(&0u32.to_be_bytes());
        raw.extend_from_slice(&0u32.to_be_bytes());
        // SEND_UNRELIABLE (ch 0, rel_seq 0, unrel_seq 1, len 5, "12345")
        raw.push(CMD_SEND_UNRELIABLE);
        raw.push(0);
        raw.extend_from_slice(&0u16.to_be_bytes());
        raw.extend_from_slice(&1u16.to_be_bytes());
        raw.extend_from_slice(&5u16.to_be_bytes());
        raw.extend_from_slice(b"12345");
        // SEND_RELIABLE | ACK (ch 0, seq 1, len 2, "ok")
        raw.push(CMD_SEND_RELIABLE | CMD_FLAG_ACKNOWLEDGE);
        raw.push(0);
        raw.extend_from_slice(&1u16.to_be_bytes());
        raw.extend_from_slice(&2u16.to_be_bytes());
        raw.extend_from_slice(b"ok");

        bus.borrow_mut()
            .queues
            .get_mut(&SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877))
            .unwrap()
            .push_back((SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40003), raw));

        let ev = host.service(now + 5);
        assert_eq!(
            ev,
            Some(EnetEvent::Receive {
                peer_id: 0,
                channel_id: 0,
                data: b"ok".to_vec(),
            })
        );
        // Verify host sent ACKs back to client socket (for both BANDWIDTH_LIMIT and SEND_RELIABLE)
        let client_q = &bus.borrow().queues[&SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40003)];
        assert!(
            !client_q.is_empty(),
            "host must ACK BANDWIDTH_LIMIT & SEND_RELIABLE"
        );
        let _ = c_peer;
    }

    #[test]
    fn reliable_sequence_wraps_cleanly_across_u16_max() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = EnetHost::new(MockSocket::bind(&bus, 27877), 32, 1, 31);
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40004), 1, 1, 41);
        let c_peer = client
            .connect(
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877),
                1,
                0x0147_4E4B,
            )
            .unwrap();
        let mut now = 10u32;
        pump_pair(&mut host, &mut client, &mut now, 10, 10);

        // Fast-forward channel 0 sequence right before 0xFFFF wraparound
        client.peers[usize::from(c_peer)].channels[0].outgoing_reliable_seq = 0xFFFE;
        host.peers[0].channels[0].incoming_reliable_seq = 0xFFFE;

        assert!(client.send_reliable(c_peer, 0, b"a"));
        assert!(client.send_reliable(c_peer, 0, b"b"));
        assert!(client.send_reliable(c_peer, 0, b"c"));
        let (h_ev, _) = pump_pair(&mut host, &mut client, &mut now, 10, 10);
        let got: Vec<Vec<u8>> = h_ev
            .into_iter()
            .filter_map(|e| match e {
                EnetEvent::Receive { data, .. } => Some(data),
                _ => None,
            })
            .collect();
        assert_eq!(got, vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()]);
        assert_eq!(host.peers[0].channels[0].incoming_reliable_seq, 1);
    }

    #[test]
    fn enforces_waiting_data_cap_and_cleans_overlapping_fragments() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = EnetHost::new(MockSocket::bind(&bus, 27877), 32, 1, 51);
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40005), 1, 1, 61);
        let _c_peer = client
            .connect(
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877),
                1,
                0x0147_4E4B,
            )
            .unwrap();
        let mut now = 10u32;
        pump_pair(&mut host, &mut client, &mut now, 10, 10);

        // Attempt to allocate 5 x 4 MiB (= 20 MiB > 16 MiB cap) via valid-geometry fragments
        // (1024-byte chunks -> 4096 fragments per 4 MiB packet) without completing them.
        let peer_word = host.peers[0].incoming_peer_id
            | HEADER_FLAG_SENT_TIME
            | (u16::from(host.peers[0].incoming_session_id) << HEADER_SESSION_SHIFT);
        let chunk_len = 1024usize;
        let frag_count = (ENET_MAX_PACKET_SIZE / chunk_len) as u32;
        for k in 0..5u16 {
            let start_seq = 10 + k * 2;
            let mut raw = Vec::new();
            raw.extend_from_slice(&peer_word.to_be_bytes());
            raw.extend_from_slice(&(now as u16).to_be_bytes());
            raw.push(CMD_SEND_FRAGMENT | CMD_FLAG_ACKNOWLEDGE);
            raw.push(0);
            raw.extend_from_slice(&start_seq.to_be_bytes());
            raw.extend_from_slice(&start_seq.to_be_bytes()); // start_seq
            raw.extend_from_slice(&(chunk_len as u16).to_be_bytes()); // frag_len
            raw.extend_from_slice(&frag_count.to_be_bytes()); // frag_count
            raw.extend_from_slice(&0u32.to_be_bytes()); // frag_num
            raw.extend_from_slice(&(ENET_MAX_PACKET_SIZE as u32).to_be_bytes()); // total_len = 4 MiB
            raw.extend_from_slice(&0u32.to_be_bytes()); // offset
            raw.resize(raw.len() + chunk_len, 0xAB);
            bus.borrow_mut()
                .queues
                .get_mut(&SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877))
                .unwrap()
                .push_back((SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40005), raw));
        }
        host.service(now + 10);
        assert!(
            host.peers[0].total_waiting_data <= ENET_MAX_WAITING_DATA,
            "waiting data must stay bounded"
        );
        assert_eq!(host.peers[0].channels[0].incoming_reliable.len(), 3);

        // Sparse 1-fragment and 2-fragment OOM bombs + overlapping fragments must be rejected.
        let inject_frag = |start_seq: u16,
                           frag_len: u16,
                           frag_count: u32,
                           frag_num: u32,
                           total_len: u32,
                           offset: u32| {
            let mut raw = Vec::new();
            raw.extend_from_slice(&peer_word.to_be_bytes());
            raw.extend_from_slice(&(now as u16).to_be_bytes());
            raw.push(CMD_SEND_FRAGMENT | CMD_FLAG_ACKNOWLEDGE);
            raw.push(0);
            raw.extend_from_slice(&start_seq.to_be_bytes());
            raw.extend_from_slice(&start_seq.to_be_bytes());
            raw.extend_from_slice(&frag_len.to_be_bytes());
            raw.extend_from_slice(&frag_count.to_be_bytes());
            raw.extend_from_slice(&frag_num.to_be_bytes());
            raw.extend_from_slice(&total_len.to_be_bytes());
            raw.extend_from_slice(&offset.to_be_bytes());
            raw.resize(raw.len() + usize::from(frag_len), 0xCD);
            bus.borrow_mut()
                .queues
                .get_mut(&SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877))
                .unwrap()
                .push_back((SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40005), raw));
        };
        // 1-frag sparse bomb (1 byte claiming 4 MiB)
        inject_frag(200, 1, 1, 0, ENET_MAX_PACKET_SIZE as u32, 0);
        // 2-frag sparse bomb (1 byte claiming 4 MiB)
        inject_frag(202, 1, 2, 0, ENET_MAX_PACKET_SIZE as u32, 0);
        // Overlapping 2-frag payload (frag 1 reuses offset 0)
        inject_frag(204, 1000, 2, 0, 2000, 0);
        inject_frag(204, 1000, 2, 1, 2000, 0);
        host.service(now + 20);
        assert!(
            host.pop_event().is_none(),
            "malformed fragments must not dispatch"
        );
        assert!(
            !host.peers[0].channels[0]
                .incoming_reliable
                .contains_key(&200)
        );
        assert!(
            !host.peers[0].channels[0]
                .incoming_reliable
                .contains_key(&202)
        );

        // 346-command ACK flood in a single datagram must be capped at ENET_MAX_PACKET_COMMANDS.
        host.peers[0].acknowledgements.clear();
        let mut flood = Vec::new();
        flood.extend_from_slice(&peer_word.to_be_bytes());
        flood.extend_from_slice(&(now as u16).to_be_bytes());
        for i in 0..346u16 {
            flood.push(CMD_PING | CMD_FLAG_ACKNOWLEDGE);
            flood.push(CONTROL_CHANNEL_ID);
            flood.extend_from_slice(&i.to_be_bytes());
        }
        host.handle_datagram(
            &flood,
            SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40005),
            now + 30,
        );
        assert!(host.peers[0].acknowledgements.len() <= ENET_MAX_PACKET_COMMANDS);

        // Outgoing data queue enforces ENET_MAX_OUTGOING_DATA_BYTES cap.
        let big = vec![0x55u8; ENET_MAX_PACKET_SIZE];
        let mut accepted = 0usize;
        for _ in 0..6 {
            if host.send_reliable(0, 0, &big) {
                accepted += 1;
            }
        }
        assert_eq!(accepted, 4, "outgoing_data must cap at 16 MiB");
    }

    #[test]
    fn peer_timeout_and_invalid_verify_connect_rejected() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = EnetHost::new(MockSocket::bind(&bus, 27877), 32, 1, 71);
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40006), 1, 1, 81);
        let c_peer = client
            .connect(
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877),
                1,
                0x0147_4E4B,
            )
            .unwrap();
        let mut now = 10u32;
        pump_pair(&mut host, &mut client, &mut now, 10, 10);
        assert_eq!(host.peer_state(0), PeerState::Connected);

        // Stop servicing client (100% blackhole) and advance time until host pings and times out
        let mut disconnected = false;
        for _ in 0..400 {
            now = now.wrapping_add(150);
            if matches!(
                host.service(now),
                Some(EnetEvent::Disconnect { peer_id: 0, .. })
            ) {
                disconnected = true;
                break;
            }
        }
        assert!(disconnected, "blackholed peer must time out");

        // Invalid VERIFY_CONNECT with out_sess=9 must fail closed to Zombie -> Disconnect
        let mut c2 = EnetHost::new(MockSocket::bind(&bus, 40007), 1, 1, 91);
        let p2 = c2
            .connect(
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877),
                1,
                0x0147_4E4B,
            )
            .unwrap();
        let connect_id = c2.peers[usize::from(p2)].connect_id;
        let mut bad_verify = Vec::new();
        bad_verify.extend_from_slice(&(p2 | HEADER_FLAG_SENT_TIME).to_be_bytes());
        bad_verify.extend_from_slice(&10u16.to_be_bytes());
        bad_verify.push(CMD_VERIFY_CONNECT | CMD_FLAG_ACKNOWLEDGE);
        bad_verify.push(CONTROL_CHANNEL_ID);
        bad_verify.extend_from_slice(&1u16.to_be_bytes());
        bad_verify.extend_from_slice(&0u16.to_be_bytes()); // outgoing_peer_id
        bad_verify.push(0); // in_sess
        bad_verify.push(9); // invalid out_sess (> 3)
        bad_verify.extend_from_slice(&ENET_HOST_DEFAULT_MTU.to_be_bytes());
        bad_verify.extend_from_slice(&ENET_PROTOCOL_MAXIMUM_WINDOW_SIZE.to_be_bytes());
        bad_verify.extend_from_slice(&1u32.to_be_bytes());
        bad_verify.extend_from_slice(&0u32.to_be_bytes());
        bad_verify.extend_from_slice(&0u32.to_be_bytes());
        bad_verify.extend_from_slice(&ENET_PEER_THROTTLE_INTERVAL.to_be_bytes());
        bad_verify.extend_from_slice(&ENET_PEER_THROTTLE_ACCELERATION.to_be_bytes());
        bad_verify.extend_from_slice(&ENET_PEER_THROTTLE_DECELERATION.to_be_bytes());
        bad_verify.extend_from_slice(&connect_id.to_ne_bytes());
        bus.borrow_mut()
            .queues
            .get_mut(&SocketAddrV4::new(Ipv4Addr::LOCALHOST, 40007))
            .unwrap()
            .push_back((SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877), bad_verify));
        let ev = c2.service(20);
        assert!(matches!(ev, Some(EnetEvent::Disconnect { .. })));
        let _ = c_peer;
    }

    #[test]
    fn disconnect_during_connecting_sends_packet_and_resets_cleanly() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40008), 1, 1, 101);
        let target = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877);
        bus.borrow_mut().queues.entry(target).or_default();
        let peer = client.connect(target, 1, 0x0147_4E4B).unwrap();
        assert_eq!(client.peer_state(peer), PeerState::Connecting);

        client.disconnect(peer, 7);
        assert_eq!(client.peer_state(peer), PeerState::Disconnected);
        assert_eq!(client.pop_event(), None);
        assert!(
            !bus.borrow().queues[&target].is_empty(),
            "immediate unsequenced DISCONNECT must be transmitted"
        );
    }

    #[test]
    fn lan_rtt_respects_min_rto_floor_under_wifi_jitter() {
        let bus = Rc::new(RefCell::new(MockBusState::default()));
        let mut host = EnetHost::new(MockSocket::bind(&bus, 27877), 32, 1, 31);
        let mut client = EnetHost::new(MockSocket::bind(&bus, 40010), 1, 1, 32);
        let c_peer = client
            .connect(
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, 27877),
                1,
                0x0147_4E4B,
            )
            .unwrap();

        // Complete handshake with fast 2 ms LAN RTT so peer RTT drops to 2 ms.
        let mut now = 100u32;
        let _ = pump_pair(&mut host, &mut client, &mut now, 10, 2);
        assert_eq!(client.peer_state(c_peer), PeerState::Connected);
        assert!(client.send_reliable(c_peer, 0, b"calibrate"));
        let _ = pump_pair(&mut host, &mut client, &mut now, 6, 2);

        // Send a reliable packet and advance 30 ms without servicing the host (normal WiFi jitter):
        // must NOT trigger spurious retransmissions before ENET_PEER_MIN_RTO_MS (50 ms).
        let sent_before = bus.borrow().sent_count;
        assert!(client.send_reliable(c_peer, 0, b"payload"));
        client.flush(now);
        assert_eq!(bus.borrow().sent_count, sent_before + 1);
        for _ in 0..15 {
            now = now.wrapping_add(2);
            let _ = client.service(now);
        }
        assert_eq!(
            bus.borrow().sent_count,
            sent_before + 1,
            "30 ms WiFi jitter must not trigger premature ENet retransmission"
        );

        // Advancing past ENET_PEER_MIN_RTO_MS (50 ms) DOES retransmit a genuinely dropped packet.
        for _ in 0..15 {
            now = now.wrapping_add(2);
            let _ = client.service(now);
        }
        assert!(
            bus.borrow().sent_count > sent_before + 1,
            "packet unacked beyond ENET_PEER_MIN_RTO_MS must retransmit"
        );
    }
}
