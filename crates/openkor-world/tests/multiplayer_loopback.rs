#![forbid(unsafe_code)]

//! Headless paired host + client loopback integration tests for Wave 2
//! (`multiplayer-world-sync`) over the real `openkor-net` ENet 1.3.18 `TransportCore`
//! wire protocol and retail `../game/{MENV,MTR,MTB}` maps.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::net::{Ipv4Addr, SocketAddrV4};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use openkor_net::enet::PacketSocket;
use openkor_net::records::END_GAME_PHASE_NET_RESTART;
use openkor_net::transport::{
    DEFAULT_PORT, HOST_PLAYER_ID, JoinResult, SessionTransport, TransportCore, TransportEvent,
};
use openkor_vfs::HostFs;
use openkor_world::mp_sync::{
    GuestNetKind, HostedNetKind, MpMatchResult, MultiplayerRaceType, MultiplayerStartConfig,
    TRUCKBALL_BALL_VR_ID, TruckballGoalMsg, net_command_id,
};
use openkor_world::native_host::NativeWorldHost;

fn retail_game_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
    dir.join("MTB").join("tb.b3d").is_file().then_some(dir)
}

#[derive(Default)]
struct BusState {
    inboxes: BTreeMap<SocketAddrV4, VecDeque<(SocketAddrV4, Vec<u8>)>>,
}

#[derive(Clone)]
struct LoopbackSocket {
    addr: SocketAddrV4,
    bus: Rc<RefCell<BusState>>,
}

impl LoopbackSocket {
    fn bind(addr: SocketAddrV4, bus: Rc<RefCell<BusState>>) -> Self {
        bus.borrow_mut().inboxes.entry(addr).or_default();
        Self { addr, bus }
    }
}

impl PacketSocket for LoopbackSocket {
    fn local_addr(&self) -> std::io::Result<SocketAddrV4> {
        Ok(self.addr)
    }

    fn set_broadcast(&mut self, _enabled: bool) -> std::io::Result<()> {
        Ok(())
    }

    fn send_to(&mut self, data: &[u8], to: SocketAddrV4) -> std::io::Result<usize> {
        let mut bus = self.bus.borrow_mut();
        if let Some(q) = bus.inboxes.get_mut(&to) {
            q.push_back((self.addr, data.to_vec()));
        }
        Ok(data.len())
    }

    fn recv_from(&mut self, buf: &mut [u8]) -> std::io::Result<Option<(usize, SocketAddrV4)>> {
        let mut bus = self.bus.borrow_mut();
        let Some((from, pkt)) = bus
            .inboxes
            .get_mut(&self.addr)
            .and_then(VecDeque::pop_front)
        else {
            return Ok(None);
        };
        let n = pkt.len().min(buf.len());
        buf[..n].copy_from_slice(&pkt[..n]);
        Ok(Some((n, from)))
    }
}

struct LoopbackTransport {
    core: TransportCore<LoopbackSocket>,
    now_ms: u32,
}

impl LoopbackTransport {
    fn service(&mut self, now_ms: u32) {
        self.now_ms = now_ms;
        self.core.service(now_ms);
    }
}

impl SessionTransport for LoopbackTransport {
    fn configure(&mut self, _port: u16, _address: &str) {}
    fn host(&mut self, _max_players: usize) -> JoinResult {
        JoinResult::Ready
    }
    fn join(&mut self) -> JoinResult {
        if self.core.is_joined() {
            JoinResult::Ready
        } else {
            JoinResult::NotFound
        }
    }
    fn close(&mut self) {}
    fn local_player_id(&self) -> u32 {
        self.core.local_player_id()
    }
    fn remote_players(&self) -> Vec<u32> {
        self.core.remote_players()
    }
    fn send(&mut self, player: u32, data: &[u8]) {
        self.core.send(player, data, self.now_ms);
    }
    fn receive(&mut self) -> Option<TransportEvent> {
        self.core.receive()
    }
}

fn connect_pair() -> (LoopbackTransport, LoopbackTransport, u32) {
    let bus = Rc::new(RefCell::new(BusState::default()));
    let host_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, DEFAULT_PORT);
    let client_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 41_001);

    let host_sock = LoopbackSocket::bind(host_addr, Rc::clone(&bus));
    let client_sock = LoopbackSocket::bind(client_addr, Rc::clone(&bus));

    let mut host_tr = LoopbackTransport {
        core: TransportCore::new_host(host_sock, None, DEFAULT_PORT, 8, 0x1122_3344),
        now_ms: 0,
    };
    let mut client_tr = LoopbackTransport {
        core: TransportCore::new_client(client_sock, None, DEFAULT_PORT, "127.0.0.1", 0x5566_7788),
        now_ms: 0,
    };

    let mut t = 10u32;
    for _ in 0..40 {
        client_tr.service(t);
        host_tr.service(t);
        t += 20;
        if client_tr.core.is_joined() && !host_tr.remote_players().is_empty() {
            break;
        }
    }
    assert!(client_tr.core.is_joined(), "client must join host");
    assert_eq!(host_tr.local_player_id(), HOST_PLAYER_ID);
    assert_eq!(host_tr.remote_players(), vec![client_tr.local_player_id()]);
    // Drain initial join/welcome events so game loop starts clean.
    while host_tr.receive().is_some() {}
    while client_tr.receive().is_some() {}
    (host_tr, client_tr, t)
}

fn make_pair_configs(
    race_type: MultiplayerRaceType,
    host_id: u32,
    client_id: u32,
) -> (MultiplayerStartConfig, MultiplayerStartConfig) {
    let mut nicks = [
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
    ];
    nicks[0] = "HostDriver".to_owned();
    nicks[1] = "GuestDriver".to_owned();

    let host_cfg = MultiplayerStartConfig {
        race_type,
        is_host: true,
        local_player_index: 0,
        lobby_slot: 0,
        players_count: 2,
        local_transport_id: host_id,
        remote_transport_ids: vec![client_id],
        peer_slots: std::collections::BTreeMap::from([(host_id, 0), (client_id, 1)]),
        driver_name: "HostDriver".to_owned(),
        selected_vehicle: 0,
        selected_color: 0,
        arcade: false,
        traffic_pct: 50,
        day_pct: 50,
        weather_pct: 50,
        send_rate_hz: 30,
        lobby_nicknames: nicks.to_vec(),
    };
    let client_cfg = MultiplayerStartConfig {
        race_type,
        is_host: false,
        local_player_index: 1,
        lobby_slot: 1,
        players_count: 2,
        local_transport_id: client_id,
        remote_transport_ids: vec![host_id],
        peer_slots: std::collections::BTreeMap::new(),
        driver_name: "GuestDriver".to_owned(),
        selected_vehicle: 1,
        selected_color: 1,
        arcade: false,
        traffic_pct: 50,
        day_pct: 50,
        weather_pct: 50,
        send_rate_hz: 30,
        lobby_nicknames: nicks.to_vec(),
    };
    (host_cfg, client_cfg)
}

fn pump_both(
    host: &mut NativeWorldHost,
    client: &mut NativeWorldHost,
    host_tr: &mut LoopbackTransport,
    client_tr: &mut LoopbackTransport,
    net_ms: &mut u32,
) {
    host.pump_multiplayer_transport(host_tr);
    client.pump_multiplayer_transport(client_tr);
    for _ in 0..4 {
        *net_ms = net_ms.wrapping_add(5);
        host_tr.service(*net_ms);
        client_tr.service(*net_ms);
    }
    host.pump_multiplayer_transport(host_tr);
    client.pump_multiplayer_transport(client_tr);
}

#[test]
fn ring_menv_loopback_spawns_guests_syncs_poses_and_start_lights() {
    let Some(game_dir) = retail_game_dir() else {
        return;
    };
    let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(HostFs::with_root(&game_dir));
    let (mut host_tr, mut client_tr, mut net_ms) = connect_pair();
    let (host_cfg, client_cfg) = make_pair_configs(
        MultiplayerRaceType::Circuit,
        host_tr.local_player_id(),
        client_tr.local_player_id(),
    );

    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut client = NativeWorldHost::new(Arc::clone(&vfs));
    host.start_multiplayer_game(host_cfg)
        .expect("host start Ring MENV");
    client
        .start_multiplayer_game(client_cfg)
        .expect("client start Ring MENV");

    assert_eq!(host.env.scene.scene_subdir, "MENV/");
    assert_eq!(client.env.scene.scene_subdir, "MENV/");
    assert_eq!(host.env.input.net_game_mode, 1);
    assert_eq!(client.env.input.net_game_mode, 2);
    assert_eq!(host.env.input.net_player_count, 2);
    assert_eq!(client.env.input.net_player_count, 2);

    // Set host weather to 23.25 h (nighttime) so both weather (`955`) and automatic night
    // headlights (`sync_lights_night_20916 == 1` via `NetVehIn` `+5`) replicate organically.
    host.world.core.weather.state.hour = 23.25;

    // Exchange birth (`900`), loaded (`951`), AI (`994`/`991`), weather (`955`), vel+spin (`+3`), and `NetVehIn` (`+5`).
    let mut sim_ms = 100.0;
    for _ in 0..10 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client.step_frame(sim_ms);
        pump_both(
            &mut host,
            &mut client,
            &mut host_tr,
            &mut client_tr,
            &mut net_ms,
        );
    }

    let host_mp = host.env.mp_sync.as_ref().expect("host mp_sync");
    let client_mp = client.env.mp_sync.as_ref().expect("client mp_sync");
    assert!(host_mp.loaded_flags[0] && host_mp.loaded_flags[1]);
    assert!(client_mp.loaded_flags[0] && client_mp.loaded_flags[1]);
    assert!(
        !host_mp.guest_items.is_empty(),
        "host must spawn guest vehicles from client"
    );
    assert!(
        !client_mp.guest_items.is_empty(),
        "client must spawn guest vehicles from host"
    );
    assert!(
        (client.world.core.weather.state.hour - 23.25).abs() < 0.25,
        "client weather hour must sync via 955 (got {})",
        client.world.core.weather.state.hour
    );
    // Every spawned guest vehicle must have `net_slave_372 == 1`, a populated collision hull,
    // and synced `NetVehIn` flags (lights & collision detail).
    let mut saw_guest_veh = false;
    let mut saw_host_lights_on_guest = false;
    for guest in client_mp.guest_items.values() {
        match guest {
            GuestNetKind::Vehicle { car, mover, .. } => {
                saw_guest_veh = true;
                let m = client.world.core.fleet.get(*mover).expect("guest mover");
                assert_eq!(m.item.net_slave_372, 1);
                assert!(
                    !m.local_planes.is_empty() || !m.first_pts.is_empty(),
                    "guest vehicle must have a non-empty collision hull"
                );
                let v = client.world.core.vehicles.get(*car).expect("guest car");
                assert!(v.net_mode_10168 <= 7);
                let nw = usize::try_from(v.wheel_count_10424).unwrap_or(0);
                assert!(nw >= 4, "guest vehicle must have >= 4 wheels (got {nw})");
                for (wi, wmat) in v.wheel_mats_9652.iter().enumerate().take(nw) {
                    let wm = wmat.m;
                    let pos_sq = wm[9] * wm[9] + wm[10] * wm[10] + wm[11] * wm[11];
                    assert!(
                        pos_sq > 0.1,
                        "guest wheel {wi} must be placed at its wheel frame, not collapsed at origin"
                    );
                }
                if v.sync_lights_night_20916 == 1 {
                    saw_host_lights_on_guest = true;
                }
            }
            GuestNetKind::Ball { mover, .. } => {
                let m = client.world.core.fleet.get(*mover).expect("guest mover");
                assert_eq!(m.item.net_slave_372, 1);
            }
        }
    }
    assert!(
        saw_guest_veh,
        "client must spawn at least one guest vehicle"
    );
    assert!(
        saw_host_lights_on_guest,
        "client must receive host player light flags via NetVehIn (+5)"
    );

    // Both stations start held at red light with weather hold flag set.
    assert_ne!(host.world.core.weather.state.flags & 0x0001_0000, 0);
    assert_ne!(client.world.core.weather.state.flags & 0x0001_0000, 0);

    // Host starts the race countdown -> light goes green after ~5.5 s, unlocking both peers.
    host.host_start_mp_race();
    for _ in 0..160 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client.step_frame(sim_ms);
        pump_both(
            &mut host,
            &mut client,
            &mut host_tr,
            &mut client_tr,
            &mut net_ms,
        );
        if host.world.core.player_view.start_lights.go_fired_40
            && client.world.core.player_view.start_lights.go_fired_40
        {
            break;
        }
    }

    assert!(
        host.world.core.player_view.start_lights.go_fired_40,
        "host start lights must reach green"
    );
    assert!(
        client.world.core.player_view.start_lights.go_fired_40,
        "client start lights must receive green via 981 and unlock"
    );
    assert_eq!(host.world.core.weather.state.flags & 0x0001_0000, 0);
    assert_eq!(client.world.core.weather.state.flags & 0x0001_0000, 0);
}

#[test]
fn trial_mtr_loads_and_builds_scoreboard() {
    let Some(game_dir) = retail_game_dir() else {
        return;
    };
    let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(HostFs::with_root(&game_dir));
    let (mut host_tr, mut client_tr, mut net_ms) = connect_pair();
    let (host_cfg, client_cfg) = make_pair_configs(
        MultiplayerRaceType::Trial,
        host_tr.local_player_id(),
        client_tr.local_player_id(),
    );

    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut client = NativeWorldHost::new(Arc::clone(&vfs));
    host.start_multiplayer_game(host_cfg)
        .expect("host start Trial MTR");
    client
        .start_multiplayer_game(client_cfg)
        .expect("client start Trial MTR");

    assert_eq!(host.env.scene.scene_subdir, "MTR/");
    assert_eq!(client.env.scene.scene_subdir, "MTR/");

    let mut sim_ms = 100.0;
    for _ in 0..6 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client.step_frame(sim_ms);
        pump_both(
            &mut host,
            &mut client,
            &mut host_tr,
            &mut client_tr,
            &mut net_ms,
        );
    }

    assert!(!host.world.ai.players.is_empty());
    let (rows, result) = host.mp_scoreboard();
    assert!(rows.is_empty());
    assert_eq!(result, MpMatchResult::NoResult);

    // Record Trial finishes for both drivers (replicated via `991`) and verify ascending ranking.
    let mut saw_host = false;
    let mut saw_guest = false;
    for pl in host.world.ai.players.values_mut() {
        match pl.display_name.as_deref() {
            Some("HostDriver") => {
                saw_host = true;
                pl.d800 = 42.5;
                pl.flags &= !0x4000;
            }
            Some("GuestDriver") => {
                saw_guest = true;
                pl.d800 = 51.0;
                pl.flags &= !0x4000;
            }
            _ => {}
        }
    }
    assert!(saw_host, "host AI must contain local HostDriver");
    assert!(saw_guest, "host AI must receive remote GuestDriver via 991");
    let (rows, result) = host.mp_scoreboard();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].name, "HostDriver");
    assert_eq!(rows[0].value, 42.5);
    assert_eq!(rows[1].name, "GuestDriver");
    assert_eq!(rows[1].value, 51.0);
    assert_eq!(result, MpMatchResult::Won);
}

#[test]
fn truckball_mtb_loopback_ball_goal_blink_respawn_scoring_win_and_free_911() {
    let Some(game_dir) = retail_game_dir() else {
        return;
    };
    let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(HostFs::with_root(&game_dir));
    let (mut host_tr, mut client_tr, mut net_ms) = connect_pair();
    let (host_cfg, client_cfg) = make_pair_configs(
        MultiplayerRaceType::Truckball,
        host_tr.local_player_id(),
        client_tr.local_player_id(),
    );

    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut client = NativeWorldHost::new(Arc::clone(&vfs));
    host.start_multiplayer_game(host_cfg)
        .expect("host start Truckball MTB");
    client
        .start_multiplayer_game(client_cfg)
        .expect("client start Truckball MTB");

    // Truckball skips `AiWorld`.
    assert!(host.world.ai.players.is_empty());
    assert!(client.world.ai.players.is_empty());
    assert_eq!(host.env.scene.scene_subdir, "MTB/");
    assert_eq!(client.env.scene.scene_subdir, "MTB/");

    // Only host owns the ball (`vr_id == 251_000`).
    let host_ball_net_id = host
        .env
        .mp_sync
        .as_ref()
        .unwrap()
        .hosted_items
        .iter()
        .find_map(|(&nid, k)| {
            matches!(
                k,
                HostedNetKind::Ball {
                    vr_id: TRUCKBALL_BALL_VR_ID,
                    ..
                }
            )
            .then_some(nid)
        })
        .expect("host must own Truckball ball");
    assert!(
        !client
            .env
            .mp_sync
            .as_ref()
            .unwrap()
            .hosted_items
            .values()
            .any(|k| matches!(k, HostedNetKind::Ball { .. })),
        "client must not locally own Truckball ball"
    );

    let mut sim_ms = 100.0;
    for _ in 0..8 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client.step_frame(sim_ms);
        pump_both(
            &mut host,
            &mut client,
            &mut host_tr,
            &mut client_tr,
            &mut net_ms,
        );
    }

    // Both host and client Truckball trucks must start with full fuel and intact wear ramps
    // (fresh_vehicle_desc, not zeroed VehicleResDesc300::default) and guest trucks must have wheels.
    for (label, peer) in [("host", &host), ("client", &client)] {
        let pcar = peer
            .world
            .core
            .player_view
            .player_car
            .expect("Truckball player car");
        let v = peer.world.core.vehicles.get(pcar).expect("player vehicle");
        assert!(
            v.fuel_20988 >= 0.99,
            "{label} Truckball fuel_20988 must start full (got {})",
            v.fuel_20988
        );
        let cab = peer
            .world
            .core
            .cabs
            .get(v.cab.expect("player cab"))
            .expect("cab");
        for (ri, ramp) in cab.wear.ramps.iter().enumerate() {
            assert!(
                ramp.position() >= 0.99,
                "{label} Truckball cab.wear.ramps[{ri}] must start intact (got {})",
                ramp.position()
            );
        }
        let mp = peer.env.mp_sync.as_ref().unwrap();
        let guest_car = mp
            .guest_items
            .values()
            .find_map(|g| match g {
                GuestNetKind::Vehicle { car, .. } => Some(*car),
                GuestNetKind::Ball { .. } => None,
            })
            .expect("Truckball peer must spawn guest vehicle");
        let gv = peer
            .world
            .core
            .vehicles
            .get(guest_car)
            .expect("guest vehicle");
        let gnw = usize::try_from(gv.wheel_count_10424).unwrap_or(0);
        assert!(gnw >= 4, "{label} guest truck must have >= 4 wheels");
        for (wi, wmat) in gv.wheel_mats_9652.iter().enumerate().take(gnw) {
            let wm = wmat.m;
            let pos_sq = wm[9] * wm[9] + wm[10] * wm[10] + wm[11] * wm[11];
            assert!(
                pos_sq > 0.1,
                "{label} guest truck wheel {wi} must be positioned at wheel frame, not origin"
            );
        }
    }

    // Client must have spawned guest ball with identical model/mass/body_type to host ball.
    let guest_ball_mover = match client
        .env
        .mp_sync
        .as_ref()
        .unwrap()
        .guest_items
        .get(&host_ball_net_id)
    {
        Some(GuestNetKind::Ball { mover, .. }) => *mover,
        other => panic!("client must spawn guest ball, got {other:?}"),
    };
    let host_ball_mover = host
        .env
        .mp_sync
        .as_ref()
        .unwrap()
        .truckball
        .ball_mover
        .expect("host ball mover");
    let hm = host.world.core.fleet.get(host_ball_mover).unwrap();
    let gm = client.world.core.fleet.get(guest_ball_mover).unwrap();
    assert_eq!(gm.scenery.model_id, hm.scenery.model_id);
    assert_eq!(gm.item.body_type_392, hm.item.body_type_392);
    assert_eq!(gm.item.mass, hm.item.mass);
    assert!(gm.scenery.model_id.is_some());

    // Host triggers goal #1 ($600 on `tbLamp3Key`) credited to client (`vr_slot == 1`).
    let goal1 = TruckballGoalMsg {
        net_cmd_id: net_command_id(host_ball_net_id),
        scorer_vr_slot: 1,
        amount: 600.0,
        gate_switch_name: "tbLamp3Key".to_owned(),
    };
    host.trigger_truckball_goal_host(&goal1);

    // Pump goal `980/10` -> client credits $600 -> broadcasts `953` -> host updates score.
    for _ in 0..4 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client.step_frame(sim_ms);
        pump_both(
            &mut host,
            &mut client,
            &mut host_tr,
            &mut client_tr,
            &mut net_ms,
        );
    }

    assert!(host.env.mp_sync.as_ref().unwrap().pending_ovation_sound);
    assert!(client.env.mp_sync.as_ref().unwrap().pending_ovation_sound);
    assert_eq!(
        host.env.mp_sync.as_ref().unwrap().truckball_scores[1],
        600.0
    );
    assert_eq!(
        client.env.mp_sync.as_ref().unwrap().truckball_scores[1],
        600.0
    );
    // Ball respawn moved to `ball_spawn_state == 2` (or `0` if already landed) with `+10 m` Z.
    let spawn_z = host
        .env
        .mp_sync
        .as_ref()
        .unwrap()
        .truckball
        .ball_spawn_pose
        .m[11];
    assert!(
        spawn_z >= 9.0,
        "ball spawn pose must be +10 m Z (got {spawn_z})"
    );

    // Advance > 2.0 s so the gate lamp blink turns off automatically.
    for _ in 0..45 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client.step_frame(sim_ms);
        pump_both(
            &mut host,
            &mut client,
            &mut host_tr,
            &mut client_tr,
            &mut net_ms,
        );
    }
    assert!(
        host.env
            .mp_sync
            .as_ref()
            .unwrap()
            .truckball
            .active_lamp_switch
            .is_none(),
        "gate lamp must turn off after 2.0 s"
    );

    // Goal #2 ($500 -> $1100 >= $1000) triggers win `952(3)` from client to host!
    let goal2 = TruckballGoalMsg {
        net_cmd_id: net_command_id(host_ball_net_id),
        scorer_vr_slot: 1,
        amount: 500.0,
        gate_switch_name: "tbLamp1Key".to_owned(),
    };
    host.trigger_truckball_goal_host(&goal2);
    for _ in 0..4 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client.step_frame(sim_ms);
        pump_both(
            &mut host,
            &mut client,
            &mut host_tr,
            &mut client_tr,
            &mut net_ms,
        );
    }

    assert_eq!(
        client.env.mp_sync.as_ref().unwrap().pending_mp_end_game,
        Some(END_GAME_PHASE_NET_RESTART)
    );
    assert_eq!(
        host.env.mp_sync.as_ref().unwrap().pending_mp_end_game,
        Some(END_GAME_PHASE_NET_RESTART)
    );
    let (rows, client_res) = client.mp_scoreboard();
    let (_, host_res) = host.mp_scoreboard();
    assert_eq!(rows[0].name, "GuestDriver");
    assert_eq!(rows[0].value, 1100.0);
    assert_eq!(client_res, MpMatchResult::Won);
    assert_eq!(host_res, MpMatchResult::Lost);

    // Free 911 in Truckball: damage & drain fuel, invoke recovery -> full repair + full fuel.
    let pcar = client
        .world
        .core
        .player_view
        .player_car
        .expect("client player car");
    let cab_id = client
        .world
        .core
        .vehicles
        .get(pcar)
        .and_then(|v| v.cab)
        .expect("client player cab");
    if let Some(cab) = client.world.core.cabs.get_mut(cab_id) {
        cab.wear.ramps[0].set_position(0.25);
        cab.wear.ramps[1].set_position(0.1);
    }
    assert_eq!(client.ui_call_911_recovery(true), (0, 0, false));
    let cab = client.world.core.cabs.get(cab_id).unwrap();
    assert!(cab.wear.ramps[0].position() >= 0.99);
    assert!(cab.wear.ramps[1].position() >= 0.99);
}

#[test]
fn mp_to_singleplayer_restart_restores_env_cleanly() {
    let Some(game_dir) = retail_game_dir() else {
        return;
    };
    let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(HostFs::with_root(&game_dir));
    let (host_cfg, _) = make_pair_configs(MultiplayerRaceType::Truckball, 1, 2);

    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    host.start_multiplayer_game(host_cfg)
        .expect("start Truckball");
    host.step_frame(100.0);
    assert_eq!(host.env.scene.scene_subdir, "MTB/");

    // Transition back to singleplayer `"ENV/"`.
    host.start_new_game("Driver")
        .expect("restart singleplayer after Truckball");
    assert_eq!(host.env.scene.scene_subdir, "ENV/");
    assert!(host.env.mp_sync.is_none());
    assert_eq!(host.env.input.net_game_mode, 0);
    assert_eq!(host.env.input.net_player_count, 1);
    assert!(!host.world.ai.players.is_empty());

    let mut t = 200.0;
    for _ in 0..10 {
        t += 50.0;
        host.step_frame(t);
    }
}

fn connect_trio() -> (LoopbackTransport, LoopbackTransport, LoopbackTransport, u32) {
    let bus = Rc::new(RefCell::new(BusState::default()));
    let host_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, DEFAULT_PORT);
    let client_b_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 41_101);
    let client_c_addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, 41_102);

    let mut host_tr = LoopbackTransport {
        core: TransportCore::new_host(
            LoopbackSocket::bind(host_addr, Rc::clone(&bus)),
            None,
            DEFAULT_PORT,
            8,
            0x1111_2222,
        ),
        now_ms: 0,
    };
    let mut client_b_tr = LoopbackTransport {
        core: TransportCore::new_client(
            LoopbackSocket::bind(client_b_addr, Rc::clone(&bus)),
            None,
            DEFAULT_PORT,
            "127.0.0.1",
            0x3333_4444,
        ),
        now_ms: 0,
    };
    let mut client_c_tr = LoopbackTransport {
        core: TransportCore::new_client(
            LoopbackSocket::bind(client_c_addr, Rc::clone(&bus)),
            None,
            DEFAULT_PORT,
            "127.0.0.1",
            0x5555_6666,
        ),
        now_ms: 0,
    };

    let mut t = 10u32;
    for _ in 0..60 {
        client_b_tr.service(t);
        client_c_tr.service(t);
        host_tr.service(t);
        t += 20;
        if client_b_tr.core.is_joined()
            && client_c_tr.core.is_joined()
            && host_tr.remote_players().len() == 2
        {
            break;
        }
    }
    assert!(client_b_tr.core.is_joined(), "client B must join host");
    assert!(client_c_tr.core.is_joined(), "client C must join host");
    assert_eq!(host_tr.remote_players().len(), 2);
    while host_tr.receive().is_some() {}
    while client_b_tr.receive().is_some() {}
    while client_c_tr.receive().is_some() {}
    (host_tr, client_b_tr, client_c_tr, t)
}

fn pump_trio(
    host: &mut NativeWorldHost,
    client_b: &mut NativeWorldHost,
    client_c: &mut NativeWorldHost,
    host_tr: &mut LoopbackTransport,
    client_b_tr: &mut LoopbackTransport,
    client_c_tr: &mut LoopbackTransport,
    net_ms: &mut u32,
) {
    host.flush_multiplayer_outgoing(host_tr);
    client_b.flush_multiplayer_outgoing(client_b_tr);
    client_c.flush_multiplayer_outgoing(client_c_tr);
    for _ in 0..5 {
        *net_ms += 10;
        host_tr.service(*net_ms);
        client_b_tr.service(*net_ms);
        client_c_tr.service(*net_ms);
    }
    host.pump_multiplayer_incoming(host_tr);
    client_b.pump_multiplayer_incoming(client_b_tr);
    client_c.pump_multiplayer_incoming(client_c_tr);
}

#[test]
fn three_player_trial_mtr_star_relay_finish_spoof_recovery_and_disconnect() {
    use openkor_net::inet_message::InetMessage;
    use openkor_net::records::{
        END_GAME_PHASE_HOST_LEFT, EndGameRecord, MSG_END_GAME, MSG_ITEM_BASE, MSG_RESTART_RACE,
        RestartRaceRecord,
    };
    use openkor_scene::SceneNodeKind;

    let Some(game_dir) = retail_game_dir() else {
        return;
    };
    let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(HostFs::with_root(&game_dir));
    let (mut host_tr, mut client_b_tr, mut client_c_tr, mut net_ms) = connect_trio();
    let host_id = host_tr.local_player_id();
    let b_id = client_b_tr.local_player_id();
    let c_id = client_c_tr.local_player_id();
    let nicks = vec![
        "HostDriver".to_owned(),
        "ClientB".to_owned(),
        "ClientC".to_owned(),
    ];
    let peer_slots = BTreeMap::from([(host_id, 0u8), (b_id, 1u8), (c_id, 2u8)]);

    let make_cfg = |is_host: bool,
                    slot: u8,
                    driver: &str,
                    veh: usize,
                    local_id: u32,
                    remotes: Vec<u32>,
                    slots: BTreeMap<u32, u8>| MultiplayerStartConfig {
        race_type: MultiplayerRaceType::Trial,
        is_host,
        local_player_index: slot,
        lobby_slot: slot,
        players_count: 3,
        local_transport_id: local_id,
        remote_transport_ids: remotes,
        peer_slots: slots,
        driver_name: driver.to_owned(),
        selected_vehicle: veh,
        selected_color: usize::from(slot),
        arcade: false,
        traffic_pct: 20,
        day_pct: 50,
        weather_pct: 50,
        send_rate_hz: 30,
        lobby_nicknames: nicks.clone(),
    };

    let mut host = NativeWorldHost::new(Arc::clone(&vfs));
    let mut client_b = NativeWorldHost::new(Arc::clone(&vfs));
    let mut client_c = NativeWorldHost::new(Arc::clone(&vfs));
    host.start_multiplayer_game(make_cfg(
        true,
        0,
        "HostDriver",
        0,
        host_id,
        vec![b_id, c_id],
        peer_slots.clone(),
    ))
    .expect("host start Trial");
    client_b
        .start_multiplayer_game(make_cfg(
            false,
            1,
            "ClientB",
            1,
            b_id,
            vec![host_id, c_id],
            BTreeMap::new(),
        ))
        .expect("client B start Trial");
    client_c
        .start_multiplayer_game(make_cfg(
            false,
            2,
            "ClientC",
            2,
            c_id,
            vec![host_id, b_id],
            BTreeMap::new(),
        ))
        .expect("client C start Trial");

    let mut sim_ms = 100.0;
    for _ in 0..10 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client_b.step_frame(sim_ms);
        client_c.step_frame(sim_ms);
        pump_trio(
            &mut host,
            &mut client_b,
            &mut client_c,
            &mut host_tr,
            &mut client_b_tr,
            &mut client_c_tr,
            &mut net_ms,
        );
    }

    // 1. Star relay: every station sees the other two peers loaded and spawned as guests.
    for (label, peer) in [
        ("host", &host),
        ("client_b", &client_b),
        ("client_c", &client_c),
    ] {
        let mp = peer.env.mp_sync.as_ref().unwrap();
        assert!(
            mp.loaded_flags[0] && mp.loaded_flags[1] && mp.loaded_flags[2],
            "{label} must see all 3 peers loaded: {:?}",
            &mp.loaded_flags[..3]
        );
        let guest_owners: std::collections::BTreeSet<u32> = mp
            .guest_items
            .values()
            .filter_map(|g| match g {
                GuestNetKind::Vehicle { owner_peer, .. } => Some(*owner_peer),
                GuestNetKind::Ball { .. } => None,
            })
            .collect();
        assert!(
            guest_owners.len() >= 2,
            "{label} must see guest vehicles from both remote peers, got {guest_owners:?}"
        );
    }

    // 2. Host starts race countdown -> all 3 stations reach green light.
    host.host_start_mp_race();
    for _ in 0..160 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client_b.step_frame(sim_ms);
        client_c.step_frame(sim_ms);
        pump_trio(
            &mut host,
            &mut client_b,
            &mut client_c,
            &mut host_tr,
            &mut client_b_tr,
            &mut client_c_tr,
            &mut net_ms,
        );
        if host.world.core.player_view.start_lights.go_fired_40
            && client_b.world.core.player_view.start_lights.go_fired_40
            && client_c.world.core.player_view.start_lights.go_fired_40
        {
            break;
        }
    }
    assert!(host.world.core.player_view.start_lights.go_fired_40);
    assert!(client_b.world.core.player_view.start_lights.go_fired_40);
    assert!(client_c.world.core.player_view.start_lights.go_fired_40);

    // 3. Ownership & host-authority spoofing from ClientC over real star relay is rejected.
    let host_veh_net_id = host
        .env
        .mp_sync
        .as_ref()
        .unwrap()
        .hosted_items
        .iter()
        .find_map(|(&nid, h)| matches!(h, HostedNetKind::Vehicle { .. }).then_some(nid))
        .expect("host hosted vehicle");
    let host_car = host.world.core.player_view.player_car.unwrap();
    let host_fuel_before = host.world.core.vehicles.get(host_car).unwrap().fuel_20988;

    let mut spoof = InetMessage::new();
    spoof
        .add_data_block(
            MSG_END_GAME,
            &EndGameRecord {
                phase: END_GAME_PHASE_HOST_LEFT,
            }
            .encode(),
        )
        .unwrap();
    spoof
        .add_data_block(MSG_RESTART_RACE, &RestartRaceRecord.encode())
        .unwrap();
    let mut drain_fuel = Vec::new();
    drain_fuel.extend_from_slice(&net_command_id(host_veh_net_id).to_le_bytes());
    drain_fuel.extend_from_slice(&9_i32.to_le_bytes());
    drain_fuel.extend_from_slice(&20988_i32.to_le_bytes());
    drain_fuel.extend_from_slice(&4_i32.to_le_bytes());
    drain_fuel.extend_from_slice(&0.0_f32.to_le_bytes());
    spoof.add_data_block(MSG_ITEM_BASE, &drain_fuel).unwrap();
    client_c_tr.send(openkor_net::transport::ALL_PLAYERS, spoof.as_bytes());

    for _ in 0..3 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client_b.step_frame(sim_ms);
        client_c.step_frame(sim_ms);
        pump_trio(
            &mut host,
            &mut client_b,
            &mut client_c,
            &mut host_tr,
            &mut client_b_tr,
            &mut client_c_tr,
            &mut net_ms,
        );
    }
    assert_eq!(host.env.mp_sync.as_ref().unwrap().pending_mp_end_game, None);
    assert_eq!(
        client_b.env.mp_sync.as_ref().unwrap().pending_mp_end_game,
        None
    );
    assert!(!host.env.mp_sync.as_ref().unwrap().pending_mp_restart);
    assert!(!client_b.env.mp_sync.as_ref().unwrap().pending_mp_restart);
    assert!(
        (host.world.core.vehicles.get(host_car).unwrap().fuel_20988 - host_fuel_before).abs()
            < 0.05,
        "spoofed 980/9 must not drain host fuel"
    );

    // 4. Multiplayer critical wear (`health > 0.9`) recovers ClientB without singleplayer Game Over.
    let b_car = client_b.world.core.player_view.player_car.unwrap();
    let b_body = client_b.world.core.vehicles.get(b_car).unwrap().body;
    let b_cab = client_b
        .world
        .core
        .vehicles
        .get(b_car)
        .unwrap()
        .cab
        .unwrap();
    if let Some(m) = client_b.world.core.fleet.get_mut(b_body) {
        for slot in &mut m.damage_slots {
            slot.progress.part = 1.0;
        }
    }
    if let Some(v) = client_b.world.core.vehicles.get_mut(b_car) {
        for r in &mut v.ramps_21152[0..4] {
            r.set_position(1.0);
        }
    }
    if let Some(cab) = client_b.world.core.cabs.get_mut(b_cab) {
        for r in &mut cab.wear.wear_ramps {
            r.frac = 1.0;
        }
    }
    let health_before = client_b.world.core.vehicles.car_health_555500(
        b_car,
        &client_b.world.core.fleet,
        &client_b.world.core.cabs,
    );
    assert!(
        health_before > 0.9,
        "setup must cross >0.9 wreck threshold (got {health_before})"
    );
    sim_ms += 50.0;
    client_b.step_frame(sim_ms);
    assert!(!client_b.env.play_trirr_movie);
    assert_eq!(client_b.env.ui_events.pending_end_game, None);
    let health_after = client_b.world.core.vehicles.car_health_555500(
        b_car,
        &client_b.world.core.fleet,
        &client_b.world.core.cabs,
    );
    assert!(
        health_after < 0.2,
        "MP wreck recovery must repair truck (got health={health_after})"
    );

    // 5. ClientB crosses real MTR checkpoints (0 -> 1 -> 2) -> broadcasts 992 + 952(3) to Host & ClientC.
    let mut cp_targets: Vec<(i32, openkor_scene::NodeId, openkor_math::Vec3)> = Vec::new();
    for cp in 0..=2 {
        let found = client_b
            .env
            .scene
            .graph
            .nodes()
            .iter()
            .enumerate()
            .find_map(|(i, n)| {
                let SceneNodeKind::Trigger { ref info, .. } = n.kind else {
                    return None;
                };
                if info.a != 7 || info.b != cp {
                    return None;
                }
                let nid = openkor_scene::NodeId(i as u32);
                let root = client_b.env.scene.graph.node_root(nid);
                // Collect enclosing VolumeSplit plane half-spaces (`sign * (n·p + d) > 0`).
                let mut planes: Vec<(openkor_math::Vec3, f32, f32)> = Vec::new();
                let mut seed = client_b
                    .env
                    .scene
                    .graph
                    .node(root)
                    .map_or(openkor_math::Vec3::ZERO, |r| r.sphere.center);
                let mut child = nid;
                while let Some(pid) = client_b.env.scene.graph.node(child).and_then(|c| c.parent) {
                    let Some(pn) = client_b.env.scene.graph.node(pid) else {
                        break;
                    };
                    if let SceneNodeKind::VolumeSplit { ref shape } = pn.kind {
                        match *shape {
                            openkor_scene::SceneShape::Plane(pl) => {
                                let in_slot0 = pn.slots.first().is_some_and(|s| s.contains(&child));
                                let sign = if in_slot0 { 1.0_f32 } else { -1.0_f32 };
                                planes.push((pl.normal, pl.d, sign));
                            }
                            openkor_scene::SceneShape::SphereInside { center, .. } => {
                                seed = center;
                            }
                            openkor_scene::SceneShape::CylinderInside { origin, .. } => {
                                seed = origin;
                            }
                            _ => {}
                        }
                    }
                    child = pid;
                }
                if planes.is_empty() {
                    return None;
                }
                // Alternating projection finds a point strictly inside the checkpoint volume.
                let mut p = seed;
                for _ in 0..40 {
                    for &(normal, d, sign) in &planes {
                        let signed = sign * (normal.dot(p) as f32 + d);
                        if signed < 1.0 {
                            let n2 = (normal.length_sq() as f32).max(1e-6);
                            p += normal * (sign * (1.0 - signed) / n2);
                        }
                    }
                }
                Some((cp, root, p))
            });
        if let Some(t) = found {
            cp_targets.push(t);
        }
    }
    assert_eq!(cp_targets.len(), 3, "MTR must contain checkpoints 0, 1, 2");

    // Advance simulation clock past 11 s of race time (SimClock clamps per-frame dt) so
    // `finish_player` records `d800 > 10.0` and appears on the scoreboard.
    for _ in 0..130 {
        sim_ms += 90.0;
        client_b.step_frame(sim_ms);
    }
    let cam_delta = client_b.world.core.player_view.camera_delta_556();
    for (cp, root_nid, center) in cp_targets {
        let room_handle = openkor_world::native_scene::NativeSceneAdapter::encode_node(root_nid);
        let hits = client_b.env.scene.query_world_events(room_handle, center);
        assert!(
            hits.iter().any(|e| e.a == 7 && e.b == cp),
            "cp {cp} center {center:?} in root {root_nid:?} did not trigger event 7: hits={hits:?}"
        );
        if let Some(m) = client_b.world.core.fleet.get_mut(b_body) {
            let mut mat = openkor_math::Mat3x4::IDENTITY;
            mat.m[9] = center.x - cam_delta[0];
            mat.m[10] = center.y - cam_delta[1];
            mat.m[11] = center.z - (cam_delta[2] - 1.0);
            m.item.room = room_handle;
            m.item.mat500 = mat;
            m.item.mat548 = mat;
            m.item.mat596 = mat.inverse();
            m.item.mat3172 = mat;
            m.item.vel = [0.0; 3];
            if let Some(cab) = client_b.world.core.cabs.get_mut(b_cab) {
                cab.pose.mat16 = mat;
                cab.pose.vel_64 = openkor_math::Vec3::ZERO;
            }
        }
        sim_ms += 50.0;
        client_b.step_frame(sim_ms);
        assert_eq!(
            client_b.env.race_checkpoint,
            if cp == 2 { -1 } else { cp },
            "after cp {cp}, race_state={} flags={:#x}",
            client_b.world.ai.race_state(),
            client_b
                .world
                .core
                .vehicles
                .get(b_car)
                .and_then(|v| v.player)
                .map_or(0, |p| client_b.world.ai.player_flags(p))
        );
        host.step_frame(sim_ms);
        client_c.step_frame(sim_ms);
        pump_trio(
            &mut host,
            &mut client_b,
            &mut client_c,
            &mut host_tr,
            &mut client_b_tr,
            &mut client_c_tr,
            &mut net_ms,
        );
    }

    assert_eq!(
        client_b.env.mp_sync.as_ref().unwrap().pending_mp_end_game,
        Some(END_GAME_PHASE_NET_RESTART)
    );
    assert_eq!(
        host.env.mp_sync.as_ref().unwrap().pending_mp_end_game,
        Some(END_GAME_PHASE_NET_RESTART),
        "host must receive ClientB's Trial finish 952(3)"
    );
    assert_eq!(
        client_c.env.mp_sync.as_ref().unwrap().pending_mp_end_game,
        Some(END_GAME_PHASE_NET_RESTART),
        "client C must receive ClientB's Trial finish 952(3) via host relay"
    );
    let (host_rows, _) = host.mp_scoreboard();
    let (c_rows, _) = client_c.mp_scoreboard();
    assert!(
        host_rows
            .iter()
            .any(|r| r.name == "ClientB" && r.value > 10.0),
        "host scoreboard must include ClientB finish time via 992: {host_rows:?}"
    );
    assert!(
        c_rows.iter().any(|r| r.name == "ClientB" && r.value > 10.0),
        "client C scoreboard must include ClientB finish time via relayed 992: {c_rows:?}"
    );

    // 6. Mid-match disconnect of ClientB cleans up its guest vehicle, foreign AI player, and lobby slot
    //    on both Host and ClientC while keeping `players_count == 3`.
    client_b_tr.core.begin_graceful_disconnect();
    for _ in 0..8 {
        sim_ms += 50.0;
        host.step_frame(sim_ms);
        client_c.step_frame(sim_ms);
        host.flush_multiplayer_outgoing(&mut host_tr);
        client_c.flush_multiplayer_outgoing(&mut client_c_tr);
        for _ in 0..5 {
            net_ms += 10;
            host_tr.service(net_ms);
            client_b_tr.service(net_ms);
            client_c_tr.service(net_ms);
        }
        host.pump_multiplayer_incoming(&mut host_tr);
        client_c.pump_multiplayer_incoming(&mut client_c_tr);
    }

    for (label, peer) in [("host", &host), ("client_c", &client_c)] {
        let mp = peer.env.mp_sync.as_ref().unwrap();
        assert_eq!(
            mp.config.players_count, 3,
            "{label} must preserve players_count"
        );
        assert_eq!(
            mp.config.lobby_nicknames[1], "",
            "{label} must clear departed ClientB's lobby slot"
        );
        assert_eq!(mp.config.lobby_nicknames[2], "ClientC");
        assert!(!mp.loaded_flags[1]);
        assert!(
            !mp.guest_items.values().any(|g| g.owner_peer() == b_id),
            "{label} must remove ClientB's guest vehicles"
        );
        assert!(
            !peer
                .world
                .ai
                .players
                .values()
                .any(|pl| (pl.flags & 0x100) != 0 && pl.dw712 == b_id),
            "{label} must remove ClientB's foreign AI player"
        );
    }
}
