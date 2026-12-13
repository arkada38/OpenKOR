# rust-net Specification

## Purpose

Provide a 100% pure-Rust (`#![forbid(unsafe_code)]`) headless networking crate (`crates/openkor-net`) implementing King of the Road: Enhanced wire-compatible ENet 1.3.18 UDP transport, star-topology relay, LAN discovery, retail `InetMessage` packet framing, typed multiplayer wire records (`900..=994`), and lobby session management across Windows, Linux, macOS, and Android.

## Requirements

### Requirement: Pure-Rust Headless Crate Safety and Layering
The workspace SHALL provide `crates/openkor-net` declaring `#![forbid(unsafe_code)]` with Edition `2024` and zero dependencies on GPU, audio, windowing, or third-party C/FFI crates.

#### Scenario: Workspace audit passes with openkor-net
- **WHEN** `uv run python tools/rust_audit.py` inspects the workspace after adding `crates/openkor-net`
- **THEN** it reports `0` violations, `#![forbid(unsafe_code)]` enforced, and headless domain layering satisfied.

### Requirement: ENet 1.3.18 Wire-Compatible Reliable Transport
`openkor-net` SHALL implement the ENet 1.3.18 UDP wire protocol on channel `0` with big-endian protocol headers, `CONNECT`/`VERIFY_CONNECT`/`ACKNOWLEDGE` handshake, session-ID negotiation, reliable ordered delivery, fragmentation and reassembly for payloads exceeding MTU, retransmission on timeout, `PING` keepalive, and graceful `disconnect_later`.

#### Scenario: Client connects and exchanges fragmented reliable payloads with host
- **WHEN** a client connects to a host with `channel_count = 1` and sends both small and multi-MTU (>1400 B) reliable payloads
- **THEN** both peers complete the `CONNECT` / `VERIFY_CONNECT` / `ACKNOWLEDGE` handshake and deliver every payload in exact sequence order with byte-identical content.

#### Scenario: Packet loss and out-of-order datagrams recover reliably
- **WHEN** datagrams carrying fragments or reliable commands are dropped, duplicated, or reordered in transit
- **THEN** the sender retransmits unacknowledged commands after timeout and the receiver reassembles and delivers packets in strict sequence order without duplicates.

#### Scenario: Interoperability with C ENet 1.3.18
- **WHEN** a pure-Rust `openkor-net` peer connects as client to a C ENet 1.3.18 host or serves as host for a C ENet 1.3.18 client
- **THEN** both sides establish connection with matching `connect` data, exchange small and fragmented reliable packets cleanly, and disconnect gracefully.

### Requirement: King Enhanced Star Transport and LAN Discovery
`openkor-net` SHALL implement the King Enhanced star-topology transport over ENet channel `0` using `PROTOCOL_MAGIC = 0x0147_4E4B` (`"KNG"` + version `1`), default game port `27877`, LAN discovery on `port + 1` with 8-byte `DiscoveryPacket` (`magic`, `kind`, `port`), and control/data frames (`kPacketData = 0`, `kPacketWelcome = 1`, `kPacketJoined = 2`, `kPacketLeft = 3`).

#### Scenario: Version mismatch rejected on connect
- **WHEN** a client initiates an ENet connection with a `data` word other than `PROTOCOL_MAGIC`
- **THEN** the host disconnects that peer with disconnect reason `REJECT_WRONG_VERSION` (`1`) and does not emit a player-joined event.

#### Scenario: Host authenticates sender and relays star traffic
- **WHEN** client `A` sends `kPacketData` with a spoofed `from` field addressed to `ALL_PLAYERS` (`0`) or client `B`
- **THEN** the host overwrites `from` with client `A`'s authenticated player ID before relaying and delivers locally when addressed to `0` or `HOST_PLAYER_ID` (`1`).

#### Scenario: LAN discovery finds host on port + 1
- **WHEN** a client configured with an empty address sends a `DiscoveryPacket` query to `port + 1`
- **THEN** a listening host replies with `DiscoveryPacket` kind `2` carrying its game port and the client automatically initiates an ENet connection to that host.

#### Scenario: Host disconnect clears client session peers without auto-reconnect
- **WHEN** the host disconnects from a joined client
- **THEN** the client emits `PlayerLeft` events for every known remote player, clears its server peer handle, and retains `joined = true` so it does not spuriously auto-reconnect.

### Requirement: Retail InetMessage Packet Framing
`openkor-net` SHALL encode and decode retail / King Enhanced `InetMessage` packets with 8-byte little-endian header `[total_size, block_count]` and typed blocks `0x07` (Pose, 30 B), `0x2A` (IntFloat, 9 B), `0x2D` (IntPair, 9 B), and `0x78` (Data, `9 + len` B), rejecting malformed or truncated buffers fail-closed.

#### Scenario: Mixed-block InetMessage round-trip
- **WHEN** an `InetMessage` containing Pose (`0x07`), IntFloat (`0x2A`), IntPair (`0x2D`), and Data (`0x78`) blocks is encoded and decoded
- **THEN** every block type, ID, and payload round-trips byte-identically and the 8-byte header matches total length and block count.

#### Scenario: Malformed InetMessage rejected fail-closed
- **WHEN** a decoder receives a buffer with mismatched `total_size`, unknown block tag, truncated block, or overflowing data length
- **THEN** decoding returns a typed `InetMessageError` without panicking or reading out of bounds.

### Requirement: Typed Multiplayer Wire Records
`openkor-net` SHALL define retail / King Enhanced message ID constants (`900..=999`) and explicit little-endian codecs for all fixed-layout multiplayer payloads (item birth/state/room, lobby join/setup/loaded/end/restart/score, weather, level item states, effects, vehicle switch/id, and wipers) with strict bounds validation.

#### Scenario: NetItemBirthRecord preserves exact 250-byte wire offsets
- **WHEN** a `NetItemBirthRecord` is encoded to bytes and decoded back
- **THEN** the buffer is exactly `250` bytes long with `pose` at `0x48`, `node_radius` at `0x82`, `task_id` at `0x8C`, `vr_index` at `0x96`, `net_id` at `0xA0`, and zeroed padding gaps.

#### Scenario: Variable-length and padded records match King Enhanced layouts
- **WHEN** `EffectAtPosRecord` (`28 B` Sparks/SmokePlume or `52 B` CrashDebris with 3-byte pad after `kind`), `NetItemRoomPayload` (`room\0module\0`), `WeatherSyncRecord` (`8` or `12 B`), `VehicleSwitchRecord` (`116` or `120 B`), `RaceScoreRecord` (`5 B` packed), and `EndGameRecord`/`PlayerLoadedRecord` are encoded and decoded
- **THEN** each codec preserves exact King Enhanced offsets and accepts valid short/long retail variants fail-closed.

### Requirement: Lobby Session and Player Table State Machine
`openkor-net` SHALL provide `NetSession` and `MpPlayersData` implementing King Enhanced lobby semantics: up to 8 players, duplicate-nickname rejection (`slot = 0xFF`), idempotent applicant caching for repeated `902` join requests, 1-second client `902` resend, `950` race-setup exchange, and configurable state-broadcast interval (`default 30 Hz`, `0` = every frame).

#### Scenario: Host accepts unique players and rejects duplicates or overflow
- **WHEN** clients send `902` join requests with unique nicknames up to 8 players, a repeated request from the same transport peer, and a request with an already-taken nickname or exceeding the 8-slot lobby capacity
- **THEN** unique clients receive monotonically assigned player indices and lobby slots, repeated requests from the same peer receive the identical cached answer, and duplicate-nick or overflow requests receive slot `0xFF` causing the client to close its session.

#### Scenario: Host sends RaceSetup and client receives it
- **WHEN** the host broadcasts `950` `RaceSetupRecord` to joined clients
- **THEN** each client decodes the race mode, sliders, player count, and lobby nickname table from `receive_host_settings`.

### Requirement: Bounded ENet Fragment Reassembly, Command Parsing, and Queues
`openkor-net` SHALL enforce strict memory and command bounds on untrusted ENet UDP traffic: fragment reassembly MUST validate non-overlapping fragment geometry and full byte coverage against `peer.mtu` before dispatch, datagram parsing MUST cap commands per datagram and queued acknowledgements, and host/transport outgoing and event queues MUST enforce bounded byte caps.

#### Scenario: Sparse or overlapping fragment OOM payload is rejected
- **WHEN** a peer sends a `CMD_SEND_FRAGMENT` with `frag_count = 1`, `frag_len = 1`, and `total_len = 4_194_300`, or overlapping fragments whose offsets fail ENet non-overlapping layout
- **THEN** `EnetHost` rejects the malformed fragment without allocating 4 MiB, dispatching corrupt data, or wedging `incoming_reliable_seq`

#### Scenario: Excess commands in a single datagram are truncated safely
- **WHEN** a peer sends a datagram packed with more than `ENET_MAX_PACKET_COMMANDS` (32) commands
- **THEN** `EnetHost` stops processing the datagram at the command limit and caps per-peer queued acknowledgements

#### Scenario: Event and outgoing queues remain bounded under peer stall
- **WHEN** a remote peer stops ACKing packets or floods datagrams faster than the host drains events
- **THEN** per-peer `outgoing_data` and host/transport `events` stay within their configured byte caps without unbounded RAM growth

### Requirement: Sparse Lobby Slot Reclamation on Client Disconnect
`NetSession::await_players` SHALL store lobby participants in sparse slots (`0..MAX_LOBBY_PLAYERS`, host at `0`) so disconnecting clients free their slot and nickname without shifting live clients' assigned `lobby_slot`/`player_index`.

#### Scenario: Middle-slot disconnect avoids slot collision with surviving clients
- **WHEN** Client A joins slot `1` and Client B joins slot `2`, Client A disconnects (`TransportEvent::PlayerLeft`) before race start, and Client C joins
- **THEN** Client A's nickname is released, Client C receives free slot `1` without colliding with Client B on slot `2`, and `broadcast_race_setup` keeps `lobby_nicknames` aligned with every client's `lobby_slot`

### Requirement: Lobby Host Nickname Normalization, Slot Export, and Full Event Drain
`NetSession::answer_join_request` SHALL normalize/truncate host nicknames exceeding `JoinAnswer::MAX_HOST_NICK_BYTES` instead of dropping join requests silently, `NetSession::peer_lobby_slots` SHALL export active peer-to-slot mappings, and `NetSession::receive_host_settings` SHALL loop-drain non-matching events while returning immediately on `Received` or `HostDisconnected`.

#### Scenario: Oversized host nickname still accepts joining clients
- **WHEN** a host invokes `await_players` with a `host_nick` longer than 64 bytes and a client sends `MSG_JOIN_REQUEST (902)`
- **THEN** the host replies with `MSG_JOIN_ANSWER (901)` containing the truncated host nickname and a valid lobby slot rather than dropping the request.

#### Scenario: Queued unrelated packets do not delay RaceSetup receipt
- **WHEN** non-setup packets (such as relayed `902` requests) sit ahead of `MSG_RACE_SETUP (950)` in the client transport queue
- **THEN** a single `receive_host_settings` call discards the preceding unrelated events and returns `HostSettingsPoll::Received(setup)` without consuming packets queued after `950`.

### Requirement: Joined and Connecting Clients Stop Polling LAN Discovery
`TransportCore::service_without_dns` SHALL poll the LAN discovery socket only while hosting or while an unjoined client with no active server peer or explicit address is discovering LAN hosts, avoiding idle 1 kHz `recv_from` syscalls once connecting or joined.

#### Scenario: Connected client does not poll discovery socket
- **WHEN** a client completes connection (`is_joined() == true`) and `service_without_dns` runs repeatedly
- **THEN** the discovery socket is no longer polled while the client remains joined.
