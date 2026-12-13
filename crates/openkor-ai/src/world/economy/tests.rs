use openkor_road::{
    RoadEdgeGeom, RoadNetwork, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom,
};

use super::*;
use crate::drivers::CARGO_ITEM_SLOTS;
use crate::host::{FinishEventInfo, NullAiHost};
use crate::ids::VehicleId;
use crate::orders::{ORDER_KIND_STANDARD, order_pay};
use crate::world::AiWorld;
use crate::world::loaders::weighted_pick;
use crate::world::tasks::TaskKind;
use crate::world::types::{
    Ambush, AmbushKind, DriverRole, DriverSex, DriverVehicle, Merchandise, NameEntry, NodeMeta,
    Obstacle, OrderTemplateNode, Parking, ParkingSlot, ResourceEntry, ResourceOption, Service,
    ServiceSlot, SwitchBinding, Town, TownEntry, VehicleClass, VehicleDescr,
};

fn make_economy_world() -> (AiWorld, NullAiHost) {
    let mut net = RoadNetwork::new();
    net.rooms.push(RoomGeom {
        name: Some("r0".to_owned()),
        module_name: Some("m0".to_owned()),
        objects: Vec::new(),
        edges: Vec::new(),
    });
    let mk_node = |pos: DVec3| RoadNodeGeom {
        pos,
        flags: 64 | 1 | 2,
        room_id: 0,
        module_id: 0,
        room_name: Some("r0".to_owned()),
        module_name: Some("m0".to_owned()),
        edges_out: Vec::new(),
        edges_in: Vec::new(),
    };
    net.nodes.push(mk_node(DVec3::new(0.0, 0.0, 0.0)));
    net.nodes.push(mk_node(DVec3::new(100.0, 0.0, 0.0)));
    net.nodes.push(mk_node(DVec3::new(1000.0, 0.0, 0.0)));
    net.edges.push(RoadEdgeGeom {
        id: 0,
        from_node: 0,
        to_node: 1,
        objects: vec![RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(100.0, 0.0, 0.0),
            ]),
        )],
        ..RoadEdgeGeom::default()
    });
    net.edges.push(RoadEdgeGeom {
        id: 1,
        from_node: 1,
        to_node: 2,
        objects: vec![RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(100.0, 0.0, 0.0),
                DVec3::new(1000.0, 0.0, 0.0),
            ]),
        )],
        ..RoadEdgeGeom::default()
    });
    net.nodes[0].edges_out.push(0);
    net.nodes[1].edges_in.push(0);
    net.nodes[1].edges_out.push(1);
    net.nodes[2].edges_in.push(1);
    net.finish_network();
    net.collect_room_edges();

    let mut world = AiWorld::new();
    world.road_net = net;
    world.node_meta = (0..world.road_net.nodes.len())
        .map(|_| NodeMeta::default())
        .collect();
    world.messages = vec![
        ("LICENCES_EXPIRED".to_owned(), "Expired: %d".to_owned()),
        ("NOT_ENOUGH_MONEY".to_owned(), "No money".to_owned()),
        ("NO_LICENCES".to_owned(), "No licences".to_owned()),
        ("NO_MONEY_TO_HIRE".to_owned(), "Too poor to hire".to_owned()),
        ("FORFEIT".to_owned(), "Forfeit %.0f".to_owned()),
        ("X_DAMAGED".to_owned(), "Damaged %.0f%%".to_owned()),
        ("ORDER_LOST".to_owned(), "Order lost".to_owned()),
        ("LOAD_SEIZED".to_owned(), "Load seized".to_owned()),
    ];
    world.resources = (0..CARGO_ITEM_SLOTS)
        .map(|i| ResourceEntry {
            id: format!("res{i}"),
            options: vec![
                ResourceOption {
                    label: "base".to_owned(),
                    factor: 0.0,
                },
                ResourceOption {
                    label: "upg".to_owned(),
                    factor: 100.0,
                },
            ],
        })
        .collect();
    world.merchandise = vec![
        Merchandise {
            id: "GOOD_A".to_owned(),
            weight_per_unit: 10.0,
            volume_per_unit: 5.0,
            base_price: 0.2,
            max_price: 200.0,
            flags: 8 | 16,
            fragility: 0.5,
            category: 1,
            price_scale: 1.0,
            display_name: "Cargo A".to_owned(),
        },
        Merchandise {
            id: "ILLEGAL_B".to_owned(),
            weight_per_unit: 5.0,
            volume_per_unit: 5.0,
            base_price: 0.3,
            max_price: 400.0,
            flags: 1 | 2 | 8 | 16,
            fragility: 0.2,
            category: 2,
            price_scale: 2.0,
            display_name: "Contraband B".to_owned(),
        },
    ];
    world.vehicles = vec![
        VehicleDescr {
            index: 0,
            extra_i4: 0,
            id: "ZIL".to_owned(),
            tech_name: "ZIL".to_owned(),
            class: VehicleClass::Lorry,
            weight_param: 20_000.0,
            value_param: 500.0,
            tech_type_idx: 0,
            owner_kind: 0,
            display_name: "ZIL-133".to_owned(),
            cost_ratio: 1.0,
            ..VehicleDescr::default()
        },
        VehicleDescr {
            index: 1,
            extra_i4: 1,
            id: "STORM".to_owned(),
            tech_name: "STrailerStorm".to_owned(),
            class: VehicleClass::Semitrailer,
            weight_param: 15_000.0,
            value_param: 300.0,
            tech_type_idx: 1,
            owner_kind: 0,
            display_name: "Storm Trailer".to_owned(),
            cost_ratio: 2.0,
            ..VehicleDescr::default()
        },
    ];
    world.names = vec![
        NameEntry {
            name: "Ivan".to_owned(),
            sex: DriverSex::Male,
            role: DriverRole::Trucker,
            portrait_id: 1,
            rank_id: 0,
            ..NameEntry::default()
        },
        NameEntry {
            name: "CorruptCop".to_owned(),
            sex: DriverSex::Male,
            role: DriverRole::Police,
            portrait_id: 2,
            rank_id: 1,
            ..NameEntry::default()
        },
        NameEntry {
            name: "HonestCop".to_owned(),
            sex: DriverSex::Male,
            role: DriverRole::Police,
            portrait_id: 3,
            rank_id: 0,
            ..NameEntry::default()
        },
    ];
    world.towns = vec![
        Town {
            name: "TOWN_A".to_owned(),
            title: "Alpha".to_owned(),
            sort_key: 10,
            unload_node: 0,
            primary_node: 0,
            town_costs: vec![0.0, 100.0],
            entries: vec![TownEntry {
                node_id: 0,
                flags: 1,
                slot0: Some(OrderTemplateNode {
                    cargo_id: 0,
                    illegal_cargo_id: 1,
                    disguised_cargo_id: u32::MAX,
                    dest_town: 1, // dest town index = TOWN_AA
                    timestamp: 500.0,
                    duration: 10.0,
                    reserved0: 0,
                    reserved1: 0,
                }),
                slot1: None,
            }],
            merchandise_ids: vec![0],
            ..Town::default()
        },
        Town {
            name: "TOWN_AA".to_owned(),
            title: "Apex".to_owned(),
            sort_key: 20,
            unload_node: 1,
            primary_node: 1,
            town_costs: vec![100.0, 0.0],
            entries: vec![TownEntry {
                node_id: 1,
                flags: 1,
                slot0: Some(OrderTemplateNode {
                    cargo_id: 0,
                    illegal_cargo_id: u32::MAX,
                    disguised_cargo_id: u32::MAX,
                    dest_town: 0,
                    timestamp: 600.0,
                    duration: 10.0,
                    reserved0: 0,
                    reserved1: 0,
                }),
                slot1: None,
            }],
            merchandise_ids: vec![0],
            ..Town::default()
        },
    ];

    let mut host = NullAiHost::new();
    host.car_type_costs.insert(0, (1000.0, 500.0));
    host.car_type_costs.insert(1, (0.0, 800.0));
    host.game_time = 100.0;
    world.globals.last_event_time = 100.0;
    (world, host)
}

#[test]
fn event_gating_banner_message_and_net_machines() {
    let (mut world, mut host) = make_economy_world();
    let pid = world.add_player("p1");

    // Before kind 1, other events are gated off.
    assert_eq!(world.ai_player_event(pid, 5, 0, &mut host), 0);
    assert!(host.ai_events.is_empty());

    // Kind 1 sets b792 and fires once; second kind 1 emits line 186 diagnostic.
    world.ai_player_event(pid, 1, 0, &mut host);
    assert!(world.players[&pid].b792);
    assert_eq!(host.ai_events, vec![(pid, 1, 0)]);
    world.ai_player_event(pid, 1, 0, &mut host);
    assert!(host.diagnostics.iter().any(|d| d.line == 186));

    // suppress_events blocks kind != 1 and finish event.
    world.suppress_events = true;
    world.ai_player_event(pid, 4, 0, &mut host);
    world.ai_player_finish_event(pid, Some(&FinishEventInfo::default()), &mut host);
    assert_eq!(host.ai_events.len(), 1);
    assert!(host.finish_events.is_empty());

    // Unsuppressed delivers both; 0x40000 blocks non-7 but permits kind 7.
    world.suppress_events = false;
    world.ai_player_finish_event(pid, None, &mut host);
    assert_eq!(host.finish_events.len(), 1);
    world.players.get_mut(&pid).unwrap().flags |= 0x40000;
    world.ai_player_event(pid, 4, 0, &mut host);
    world.ai_player_event(pid, 7, 0, &mut host);
    assert_eq!(host.ai_events.last(), Some(&(pid, 7, 0)));

    // events_disabled blocks even kind 7.
    world.events_disabled = true;
    world.ai_player_event(pid, 7, 99, &mut host);
    assert_eq!(host.ai_events.len(), 2);

    // Banner accumulates and resets on flush.
    world.add_to_banner(250.0);
    world.add_to_banner(50.0);
    world.flush_event_banner(6, "ok", &mut host);
    assert_eq!(world.banner_value, 0.0);
    assert_eq!(host.event_banners, vec![(6, 300.0, "ok".to_owned())]);

    // Missing message emits line 2859.
    assert_eq!(world.message_text("MISSING_KEY", &mut host), "");
    assert!(host.diagnostics.iter().any(|d| d.line == 2859));

    // Net_ListMachines rebuilds table and announces msg 994 when host.
    host.net_peers = (42, vec![100, 10]);
    world.globals.is_host = true;
    world.net_list_machines(&mut host);
    assert_eq!(host.net_sends, vec![(994, 42u32.to_le_bytes().to_vec())]);
}

#[test]
fn hire_dismiss_logo_and_swap_vehicle_balances() {
    let (mut world, mut host) = make_economy_world();
    let boss = world.add_player("boss");
    let drv = world.add_player("drv");
    {
        let pb = world.players.get_mut(&boss).unwrap();
        pb.kind = 1;
        pb.money = 5000.0;
        pb.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            ..DriverVehicle::default()
        });
        pb.pos = PositionId::at_node(0);
    }
    {
        let pd = world.players.get_mut(&drv).unwrap();
        pd.kind = 2;
        pd.money = 100.0;
        pd.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            ..DriverVehicle::default()
        });
        pd.pos = PositionId::at_node(1);
    }

    // No licences -> -3 + NO_LICENCES HUD message.
    assert_eq!(world.player_hire(boss, drv, &mut host), -3);
    assert_eq!(
        host.hud_messages.last().map(String::as_str),
        Some("No licences")
    );

    // Add licence, but insufficient money -> -6 + NO_MONEY_TO_HIRE.
    world.add_arrivals(boss, 300.0, 1);
    assert_eq!(world.player_hire(boss, drv, &mut host), -6);
    assert_eq!(
        host.hud_messages.last().map(String::as_str),
        Some("Too poor to hire")
    );

    // Fund boss -> hire succeeds, logo allocated, licence popped.
    world.players.get_mut(&boss).unwrap().money = 100_000.0;
    assert_eq!(world.player_hire(boss, drv, &mut host), 0);
    assert!(world.players[&boss].licences.is_empty());
    assert_eq!(world.players[&drv].boss.id, Some(boss));
    assert!(world.players[&boss].logo_idx >= 0);

    // Give back cargo clears boss and releases non-human logo (human keeps logo per retail).
    assert_eq!(world.player_give_back_cargo(boss, drv, 0, &mut host), 0);
    assert_eq!(world.players[&drv].boss.id, None);

    // Vehicle swap: make boss vehicle more valuable than drv via resource upgrade,
    // and verify human cannot pay returns -2 / -1.
    world
        .players
        .get_mut(&boss)
        .unwrap()
        .primary_vehicle
        .as_mut()
        .unwrap()
        .slots[0]
        .dw0 = 1;
    world.players.get_mut(&drv).unwrap().kind = 1;
    world.players.get_mut(&drv).unwrap().money = 1.0;
    assert_eq!(world.player_swap_vehicles(boss, drv, 0, &mut host), -2);
    assert_eq!(world.player_swap_vehicles(drv, boss, 0, &mut host), -1);

    // With enough money, swap succeeds and exchanges vr_id / primary_vehicle.
    world.players.get_mut(&boss).unwrap().vr_id = 10;
    world.players.get_mut(&drv).unwrap().vr_id = 20;
    world.players.get_mut(&drv).unwrap().money = 50_000.0;
    world.players.get_mut(&drv).unwrap().kind = 2;
    assert_eq!(world.player_swap_vehicles(boss, drv, 0, &mut host), 0);
    assert_eq!(world.players[&boss].vr_id, 20);
    assert_eq!(world.players[&drv].vr_id, 10);
}

#[test]
fn order_queries_bribe_codes_guilt_forfeit_hit_and_fines() {
    let (mut world, mut host) = make_economy_world();
    host.car_type_costs.insert(1, (1500.0, 800.0));
    let human = world.add_player("human");
    let cop_ok = world.add_player("cop_ok");
    let cop_no = world.add_player("cop_no");
    {
        let p = world.players.get_mut(&human).unwrap();
        p.kind = 1;
        p.money = 10_000.0;
        p.rating = 0.3;
        p.place_id = 0;
        p.pos = PositionId::at_node(0);
        let mut drv = DriverVehicle {
            vehicle_descr_idx: 0,
            ..DriverVehicle::default()
        };
        drv.slots[10].dw0 = 1; // scanner reveals illegal cargo name
        p.primary_vehicle = Some(drv);
    }
    {
        let p = world.players.get_mut(&cop_ok).unwrap();
        p.kind = 5;
        p.place_id = 1; // rank_id & 1 != 0 -> corruptible
    }
    {
        let p = world.players.get_mut(&cop_no).unwrap();
        p.kind = 5;
        p.place_id = 2; // rank_id & 1 == 0 -> refuses
    }

    // get_order_info reveals illegal cargo when slot 10 is on, and get_order_list populates town orders.
    let (rc, oi) = world.get_order_info(Some(human), 10, 0, &mut host);
    assert_eq!(rc, 0);
    assert!(oi.valid);
    assert_eq!(oi.illegal_name.as_deref(), Some("Contraband B"));
    let list = world.get_order_list(Some(human), 0, &mut host);
    assert_eq!(list.title, "Alpha");
    assert!(!list.orders.is_empty());

    // ai_random_order uses start_rng (not world_rng).
    let world_rng_before = world.world_rng;
    let _ = world.ai_random_order(Some(human), 10, &mut host);
    assert_eq!(world.world_rng, world_rng_before);

    // Give human an illegal order to TOWN_AA and verify TOWN_AA flag 0x8000, guilt, bribe, and cancel.
    let ord = PlayerOrder {
        cargo_id: 0,
        dest_town: 1,
        src_town: 0,
        pos: PositionId::at_node(0),
        quantity: 50.0,
        price: 2000.0,
        remaining_fraction: 1.0,
        deadline: 400.0,
        created: 100.0,
        route_duration: 10.0,
        order_kind: ORDER_KIND_STANDARD,
        route_cost: 100.0,
        player_refs: Vec::new(),
        ref_count: 0,
        slot_a: 1,
        slot_b: -1,
        seen_flag: -1,
    };
    world
        .players
        .get_mut(&human)
        .unwrap()
        .primary_vehicle
        .as_mut()
        .unwrap()
        .orders
        .push(ord.clone());
    world.ambushes.push(Ambush {
        name: "am_m".to_owned(),
        kind: AmbushKind::Mafia,
        ..Ambush::default()
    });
    world.account_for_change_in_load_state(human, &mut host);
    assert_ne!(world.players[&human].flags & 0x8000, 0);
    assert!(world.has_order_for_town(human, 20, &mut host));
    assert!(world.get_player_order_info(human, 0, &mut host).is_some());

    // Police bribe: corruptible returns 0, honest returns 2, zero-sum returns 1.
    world.players.get_mut(&human).unwrap().law.cglt0.d0 = 500.0;
    let (rc_ok, sum_ok) = world.query_bribe_sum(human, cop_ok, 1, &mut host);
    let (rc_no, _) = world.query_bribe_sum(human, cop_no, 1, &mut host);
    assert_eq!(rc_ok, 0);
    assert!(sum_ok > 0.0);
    assert_eq!(rc_no, 2);

    // Hit player damages cargo; huge impact destroys order and triggers forfeit + HUD.
    world.hit_player(human, 200.0, &mut host);
    assert!(world.player_first_goods(human).is_none());
    assert!(host.hud_messages.iter().any(|m| m == "Order lost"));

    // Speeding fine pushing money negative schedules Bankrupt task at queue back.
    world.players.get_mut(&human).unwrap().money = 10.0;
    world.fine_for_speeding(human, 50.0, &mut host);
    assert!(world.players[&human].money < 0.0);
    assert_eq!(
        world.scheduler.tasks.back().map(|t| t.kind),
        Some(TaskKind::Bankrupt { player: human })
    );

    // Cancel illegal orders seizes illegal entries and notifies human.
    world
        .players
        .get_mut(&human)
        .unwrap()
        .primary_vehicle
        .as_mut()
        .unwrap()
        .orders
        .push(ord);
    world.cancel_illegal_orders(human, &mut host);
    assert!(world.player_first_goods(human).is_none());
    assert!(host.hud_messages.iter().any(|m| m == "Load seized"));

    // Parking, service, merchandise, and prepare_vehicle_order queries work cleanly.
    world.parkings.push(Parking {
        name: "p0".to_owned(),
        sort_key: 7,
        assortment_cap: 2.0,
        anchor_pos: DVec3::new(1000.0, 0.0, 0.0),
        slots: vec![ParkingSlot {
            node_id: 2,
            flags: 4,
            occupant: None,
            location: "Bay 1".to_owned(),
            assortment: vec![0],
        }],
        ..Parking::default()
    });
    world.road_net.nodes[2].pos = DVec3::new(1000.0, 0.0, 0.0);
    world.services.push(Service {
        sort_key: 3,
        node_id: 1,
        pos: DVec3::new(1.0, 2.0, 3.0),
        slots: [ServiceSlot {
            flags: 1,
            rate: 1.5,
        }; CARGO_ITEM_SLOTS],
        ..Service::default()
    });
    assert_eq!(
        world.get_merchandise_properties(0, &mut host).unwrap().name,
        "Cargo A"
    );
    assert_eq!(world.service_info(0).unwrap().sort_key, 3);
    let dealer = world.add_player("dealer");
    world.players.get_mut(&dealer).unwrap().kind = 9;
    world.players.get_mut(&dealer).unwrap().pos = PositionId::at_node(0);
    let (prep_rc, prep_info) = world.prepare_vehicle_order(dealer, Some("ZIL"), &mut host);
    assert_eq!(prep_rc, 0);
    assert_eq!(prep_info.unwrap().order_fee, 600.0);

    // get_player_data returns sex as place_rank (male = 1) and computes capital.
    host.vehicle_values.insert(VehicleId::new(1), 0.5);
    let pd = world.get_player_data(human, &mut host);
    assert_eq!(pd.place_rank, 1);
    assert_eq!(pd.primary_display_name.as_deref(), Some("ZIL-133"));

    // Base distance / factor sanity.
    assert!(ai_base_distance(DVec3::new(-1720.0, 3950.0, 3.0)) == 0.0);
    assert!(ai_base_factor(-1720.0, 3950.0, 3.0) >= 2.0);
}

#[test]
fn expired_orders_go_idle_dealer_cancel_obstacle_and_licences_hud() {
    let (mut world, mut host) = make_economy_world();
    host.car_type_costs.insert(1, (1500.0, 800.0));
    let human = world.add_player("human");
    let ai_trucker = world.add_player("trucker");
    let dealer = world.add_player("dealer");
    let mafia = world.add_player("mafia");

    {
        let h = world.players.get_mut(&human).unwrap();
        h.kind = 1;
        h.money = 10_000.0;
        h.pos = PositionId::at_node(0);
        h.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            ..DriverVehicle::default()
        });
        h.licences = vec![50.0, 200.0];
    }
    // Expire licences: game_time = 100 -> 1 licence dropped + HUD message.
    world.player_expire_licences_hud(human, &mut host);
    assert_eq!(world.players[&human].licences, vec![200.0]);
    assert!(host.hud_messages.iter().any(|m| m == "Expired: 1"));

    // Expired orders removal sums full value.
    let exp_ord = PlayerOrder {
        cargo_id: 0,
        dest_town: 1,
        src_town: 0,
        pos: PositionId::at_node(0),
        quantity: 10.0,
        price: 1000.0,
        remaining_fraction: 1.0,
        deadline: 50.0, // < last_event_time (100.0)
        created: 0.0,
        route_duration: 10.0,
        order_kind: ORDER_KIND_STANDARD,
        route_cost: 100.0,
        player_refs: Vec::new(),
        ref_count: 0,
        slot_a: -1,
        slot_b: -1,
        seen_flag: -1,
    };
    world.players.get_mut(&ai_trucker).unwrap().kind = 2;
    world.players.get_mut(&ai_trucker).unwrap().primary_vehicle = Some(DriverVehicle {
        vehicle_descr_idx: 0,
        ..DriverVehicle::default()
    });
    world.set_player_position(ai_trucker, PositionId::at_node(0), &mut host);
    world.take_order(ai_trucker, &exp_ord, &mut host);
    assert!(world.player_first_goods(ai_trucker).is_some());
    let (removed, sum) = world.orders_remove_expired(ai_trucker, &mut host);
    assert!(removed);
    assert!(sum > 0.0);

    // Dealer cancel selling frees parking slot and decrements counters.
    world.parkings.push(Parking {
        name: "p0".to_owned(),
        occupied_count: 1,
        slots: vec![ParkingSlot {
            node_id: 0,
            flags: 1,
            occupant: Some(dealer),
            location: "S0".to_owned(),
            assortment: vec![0],
        }],
        ..Parking::default()
    });
    world.globals.dealers_parked = 1;
    world.globals.dealers_busy = 1;
    {
        let d = world.players.get_mut(&dealer).unwrap();
        d.kind = 9;
        d.state = 257;
        d.flags = 0x444;
        d.parking_id = 0;
        d.parking_slot = 0;
    }
    world.dealer_cancel_selling(dealer);
    assert_eq!(world.globals.dealers_parked, 0);
    assert_eq!(world.globals.dealers_busy, 0);
    assert!(world.parkings[0].slots[0].occupant.is_none());

    // Mafia bribe query (flags 8) accepts when cargo EMA > 0.
    world.players.get_mut(&mafia).unwrap().kind = 6;
    let (rc, sum) = world.query_bribe_sum(human, mafia, 8, &mut host);
    assert_eq!(rc, 0);
    assert!(sum > 0.0);

    // Obstacle info reports active when incident edge lacks flag 0x20.
    world.obstacles.push(Obstacle {
        name: "ob".to_owned(),
        switch: SwitchBinding {
            module_idx: None,
            switch_name: String::new(),
            value: true,
        },
        node_a: 0,
        node_b: 1,
        pos: DVec3::new(50.0, 0.0, 0.0),
        ..Obstacle::default()
    });
    let ob_info = world.get_obstacle_info(0, &mut host).unwrap();
    assert!(ob_info.active);

    // Go idle on trucker routes it to an order or node and sets 20s deadline.
    world.go_idle(ai_trucker, &mut host);
    assert_ne!(world.players[&ai_trucker].flags & 4, 0);
}

fn test_order(cargo_id: i32, dest_town: i32, price: f64, slot_a: i32) -> PlayerOrder {
    PlayerOrder {
        cargo_id,
        dest_town,
        src_town: 0,
        pos: PositionId::at_node(0),
        quantity: 10.0,
        price,
        remaining_fraction: 1.0,
        deadline: 500.0,
        created: 100.0,
        route_duration: 10.0,
        order_kind: ORDER_KIND_STANDARD,
        route_cost: 100.0,
        player_refs: Vec::new(),
        ref_count: 0,
        slot_a,
        slot_b: -1,
        seen_flag: -1,
    }
}

#[test]
fn review_fixes_bonus_factor_pick_random_swap_and_hit_player() {
    let (mut world, mut host) = make_economy_world();
    host.car_type_costs.insert(1, (1500.0, 800.0));
    let human = world.add_player("human");
    let human2 = world.add_player("human2");
    let rival = world.add_player("rival");
    {
        let h = world.players.get_mut(&human).unwrap();
        h.kind = 1;
        h.flags = 1;
        h.pos = PositionId::at_node(0);
        h.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            flags40: 1,
            ..DriverVehicle::default()
        });
        h.trailer_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 1,
            flags40: 1,
            ..DriverVehicle::default()
        });
    }
    {
        let h2 = world.players.get_mut(&human2).unwrap();
        h2.kind = 1;
        h2.flags = 1;
        h2.pos = PositionId::at_node(1);
        h2.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            flags40: 1,
            ..DriverVehicle::default()
        });
    }

    // #1: With trailer, route_duration scales by 1.3 while pay_base uses 1.5 (NOT 1.3).
    let (rc, oi_trl) = world.get_order_info_idx(Some(human), 0, 0, &mut host);
    assert_eq!(rc, 0);
    assert!((oi_trl.route_duration - 13.0).abs() < 1e-9);
    world
        .players
        .get_mut(&human)
        .unwrap()
        .active_orders_mut()
        .unwrap()
        .push(test_order(0, 1, 1000.0, -1));
    let poi = world.get_player_order_info(human, 0, &mut host).unwrap();
    let expected_pay_15 = order_pay(1000.0, ORDER_KIND_STANDARD, 0.0, true, 1.5);
    let wrong_pay_13 = order_pay(1000.0, ORDER_KIND_STANDARD, 0.0, true, 1.3);
    assert!((poi.pay_base - expected_pay_15).abs() < 1e-9);
    assert!((poi.pay_base - wrong_pay_13).abs() > 1.0);
    assert!(oi_trl.pay_base > 0.0);
    let (rc_no_trl, oi_no_trl) = world.get_order_info_idx(Some(human2), 0, 0, &mut host);
    assert_eq!(rc_no_trl, 0);
    assert!((oi_no_trl.route_duration - 10.0).abs() < 1e-9);

    // #2: pick_random advances RNG on 1-element slice; weighted_pick skips RNG draw.
    let mut r1 = SubtractiveRng::init_default();
    let r1_before = r1;
    assert_eq!(pick_random(&[42usize], &mut r1), Some(42));
    assert_ne!(r1, r1_before);
    let mut r2 = SubtractiveRng::init_default();
    let r2_before = r2;
    assert_eq!(weighted_pick(&[42usize], &[1.0], 1.0, &mut r2), Some(42));
    assert_eq!(r2, r2_before);

    // #4: Swapping unladen human (kind 1) with laden AI driver (kind 2, flags == 1) preserves
    // listed_players; and swapping an unladen human in scenario 1 must NOT call drivers_list_carrying
    // to wipe listed_players!
    world.players.get_mut(&human2).unwrap().kind = 2;
    {
        let rv = world.players.get_mut(&rival).unwrap();
        rv.kind = 2;
        rv.pos = PositionId::at_node(0);
        rv.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            orders: vec![test_order(0, 1, 500.0, -1)],
            ..DriverVehicle::default()
        });
    }
    world.mark_player_listed(rival);
    // First swap: human (laden, kind 1) <-> human2 (unladen, kind 2) with scenario=1 (disables
    // player_check_goods) verifies unladen human after swap does NOT wipe listed_players via
    // drivers_list_carrying (#4 fix!).
    world.globals.scenario = 1;
    assert_eq!(world.player_swap_vehicles(human, human2, 1, &mut host), 0);
    assert!(world.listed_players.contains(&rival));
    // Swap back in scenario 0: human (kind 1) gets laden vehicle back and rival stays listed!
    world.globals.scenario = 0;
    assert_eq!(world.player_swap_vehicles(human2, human, 1, &mut host), 0);
    assert!(world.listed_players.contains(&rival));

    // #6: hit_player on unladen human2 (now kind 1 for test) must NOT emit X_DAMAGED line 2859 diag.
    world.players.get_mut(&human2).unwrap().kind = 1;
    world.messages.clear();
    host.diagnostics.clear();
    world.hit_player(human2, 50.0, &mut host);
    assert!(!host.diagnostics.iter().any(|d| d.line == 2859));
    world.hit_player(human, 10.0, &mut host);
    assert!(host.diagnostics.iter().any(|d| d.line == 2859));
}

#[test]
fn bribe_query_all_kinds_and_round_format_edge_cases() {
    let (mut world, mut host) = make_economy_world();
    world.names = vec![
        crate::world::types::NameEntry {
            name: "MaleCop".to_owned(),
            sex: DriverSex::Male,
            rank_id: 1, // corruptible bit 0
            ..crate::world::types::NameEntry::default()
        },
        crate::world::types::NameEntry {
            name: "HonestCop".to_owned(),
            sex: DriverSex::Male,
            rank_id: 0,
            ..crate::world::types::NameEntry::default()
        },
        crate::world::types::NameEntry {
            name: "FemaleCiv".to_owned(),
            sex: DriverSex::Female,
            rank_id: 0,
            ..crate::world::types::NameEntry::default()
        },
    ];

    let giver = world.add_player("giver");
    let cop_corrupt = world.add_player("cop1");
    let cop_honest = world.add_player("cop2");
    let trucker = world.add_player("trucker");
    let civ_f = world.add_player("civ_f");
    let civ_m = world.add_player("civ_m");
    let other_human = world.add_player("other_human");

    let ord = test_order(0, 1, 2000.0, -1);
    {
        let g = world.players.get_mut(&giver).unwrap();
        g.kind = 1;
        g.place_id = 0;
        g.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            orders: vec![ord.clone()],
            ..DriverVehicle::default()
        });
    }
    {
        let c1 = world.players.get_mut(&cop_corrupt).unwrap();
        c1.kind = 5;
        c1.place_id = 0;
    }
    {
        let c2 = world.players.get_mut(&cop_honest).unwrap();
        c2.kind = 5;
        c2.place_id = 1;
    }
    {
        let t = world.players.get_mut(&trucker).unwrap();
        t.kind = 2;
        t.place_id = 0;
        t.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            orders: vec![ord],
            ..DriverVehicle::default()
        });
    }
    {
        let cf = world.players.get_mut(&civ_f).unwrap();
        cf.kind = 7;
        cf.place_id = 2;
        cf.vr_id = 10;
    }
    {
        let cm = world.players.get_mut(&civ_m).unwrap();
        cm.kind = 8;
        cm.place_id = 0;
        cm.vr_id = 10;
    }
    world.players.get_mut(&other_human).unwrap().kind = 1;
    host.vehicle_values.insert(VehicleId::new(10), 0.2);

    // #3: Unsupported taker kind (1 and default -1) returns (1, 0.0), not (0, 0.0).
    assert_eq!(
        world.query_bribe_sum(giver, other_human, 1, &mut host),
        (1, 0.0)
    );
    let unk = world.add_player("unk");
    assert_eq!(world.query_bribe_sum(giver, unk, 1, &mut host), (1, 0.0));

    // Kind 5: flag 2 accepts for corruptible cop, refuses for honest cop; flag 4 fails when listed_players empty.
    let (rc2, sum2) = world.query_bribe_sum(giver, cop_corrupt, 2, &mut host);
    assert_eq!(rc2, 0);
    assert!(sum2 > 0.0);
    assert_eq!(world.query_bribe_sum(giver, cop_honest, 2, &mut host).0, 2);
    assert_eq!(world.query_bribe_sum(giver, cop_corrupt, 4, &mut host).0, 1);

    // Mark trucker listed -> kind 5 flag 4 and kind 2 flags 16 & 32 work.
    world.mark_player_listed(trucker);
    let (rc4, sum4) = world.query_bribe_sum(giver, cop_corrupt, 4, &mut host);
    assert_eq!(rc4, 0);
    assert!(sum4 > 0.0);
    let (rc16, sum16) = world.query_bribe_sum(giver, trucker, 16, &mut host);
    assert!(matches!(rc16, 0 | 2));
    assert!(sum16 > 0.0);
    let (rc32, sum32) = world.query_bribe_sum(giver, trucker, 32, &mut host);
    assert!(matches!(rc32, 0 | 2));
    assert!(sum32 > 0.0);

    // Kind 7/8 flag 64: female refuses (2); male evaluates RNG roll with sum = bribe_round(0.2*5000 + 500) = 1500.
    let (rcf, sumf) = world.query_bribe_sum(giver, civ_f, 64, &mut host);
    assert_eq!(rcf, 2);
    assert_eq!(sumf, 1500.0);
    let (rcm, summ) = world.query_bribe_sum(giver, civ_m, 64, &mut host);
    assert!(matches!(rcm, 0 | 2));
    assert_eq!(summ, 1500.0);

    // #5: bribe_round edge cases including 0.0, huge f64, NaN, inf.
    assert_eq!(bribe_round(0.0), 0.0);
    assert_eq!(bribe_round(-0.0), 0.0);
    assert_eq!(bribe_round(0.5), 0.0);
    assert_eq!(bribe_round(100.0), 100.0);
    assert_eq!(bribe_round(101.0), 110.0);
    assert_eq!(bribe_round(250.0), 300.0);
    assert!(bribe_round(1e20).is_finite());
    assert_eq!(bribe_round(f64::NAN), 0.0);
    assert_eq!(bribe_round(f64::INFINITY), 0.0);

    // Formatting helpers: %%, %u, %d, %.2f, %g edge cases.
    assert_eq!(format_c_i32("100%% = %d", -7), "100% = -7");
    assert_eq!(format_c_i32("%u", -1), u32::MAX.to_string());
    assert_eq!(format_c_f64("%% %.2f", 1.5), "% 1.50");
    assert_eq!(format_c_f64("%g", 0.0), "0");
    assert_eq!(format_c_f64("%g", -0.0), "-0");
    assert_eq!(format_c_f64("%g", 123.4500), "123.45");
    assert_eq!(format_c_f64("%g", 1e-5), "1e-05");
    assert_eq!(format_c_f64("%g", 1e7), "1e+07");
    assert_eq!(format_c_f64("%g", f64::NAN), "NaN");
}

#[test]
fn account_for_guilt_and_parking_queries() {
    let (mut world, mut host) = make_economy_world();
    host.car_type_costs.insert(1, (1500.0, 800.0));
    let human = world.add_player("human");
    let parked = world.add_player("parked");
    // Test case 1: illegal cargo with seen_flag == -1 -> transitions seen_flag to 0, sets b0=1, b1=0.
    // Pick deterministic seed where first roll >= 200_000 (keeps illegal) and stolen roll < 500_000 (b64=1).
    world.world_rng = rng_from_seed(1);
    while f64::from(world.world_rng.next_mod(1_000_000).unwrap_or(0)) < 200_000.0 {}
    // Find a seed cleanly by checking the outcomes directly over a tiny deterministic loop.
    let mut saw_unseen_case = false;
    let mut saw_seen_case = false;
    let mut saw_stolen_guilt = false;
    for seed in 1u32..40 {
        world.world_rng = rng_from_seed(seed);
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.rating = 0.25; // > 0.15
            h.pos = PositionId::at_node(0);
            h.primary_vehicle = Some(DriverVehicle {
                vehicle_descr_idx: 0,
                flags40: 2, // stolen vehicle bit -> b64
                orders: vec![test_order(0, 1, 2000.0, 1)],
                ..DriverVehicle::default()
            });
        }
        world.account_for_guilt(human, &mut host);
        let law = &world.players[&human].law;
        let sf = world.players[&human]
            .primary_vehicle
            .as_ref()
            .unwrap()
            .orders[0]
            .seen_flag;
        if law.tail.b0 == 1 && law.tail.b1 == 0 && sf == 0 {
            saw_unseen_case = true;
        }
        if law.tail.b64 == 1 {
            saw_stolen_guilt = true;
        }

        // Case 2: pre-marked seen_flag == 1 -> b0=0, b1=1 when roll >= 200_000.
        world.world_rng = rng_from_seed(seed);
        world
            .players
            .get_mut(&human)
            .unwrap()
            .primary_vehicle
            .as_mut()
            .unwrap()
            .orders[0]
            .seen_flag = 1;
        world.account_for_guilt(human, &mut host);
        let law2 = &world.players[&human].law;
        if law2.tail.b0 == 0 && law2.tail.b1 == 1 {
            saw_seen_case = true;
        }
        if saw_unseen_case && saw_seen_case && saw_stolen_guilt {
            break;
        }
    }
    assert!(saw_unseen_case);
    assert!(saw_seen_case);
    assert!(saw_stolen_guilt);

    // Parking setup: parking 0 has slot 0 occupied by `parked` (stolen + owned) and slot 1 free.
    {
        let p = world.players.get_mut(&parked).unwrap();
        p.kind = 9;
        p.parking_id = 0;
        p.parking_slot = 0;
        p.pos = PositionId::at_node(0);
        p.primary_vehicle = Some(DriverVehicle {
            vehicle_descr_idx: 0,
            flags40: 3, // bits 1 | 2 -> ParkingInfo flags 4 | 8
            ..DriverVehicle::default()
        });
    }
    world.parkings.push(Parking {
        name: "P0".to_owned(),
        sort_key: 7,
        occupied_count: 1,
        slots: vec![
            ParkingSlot {
                node_id: 0,
                flags: 1, // selling -> bit 1
                occupant: Some(parked),
                location: "Bay 1".to_owned(),
                assortment: vec![0],
            },
            ParkingSlot {
                node_id: 1,
                flags: 0, // mode 0: (flags & 44) == 0
                occupant: None,
                location: "Bay 2".to_owned(),
                assortment: vec![0],
            },
            ParkingSlot {
                node_id: 1,
                flags: 32, // mode 1: (flags & 32) != 0
                occupant: None,
                location: "Bay 3".to_owned(),
                assortment: vec![0],
            },
            ParkingSlot {
                node_id: 1,
                flags: 8, // mode 2: (flags & 8) != 0
                occupant: None,
                location: "Bay 4".to_owned(),
                assortment: vec![0],
            },
        ],
        ..Parking::default()
    });

    // Modes 0/1/2 select the matching free slot respecting camera_pos distance, and invalid mode emits line 4661.
    world.camera_pos = DVec3::new(0.0, 0.0, 0.0);
    assert_eq!(
        world.find_appropriate_parking_place(0, 0.0, &mut host),
        Some((0, 1))
    );
    assert_eq!(
        world.find_appropriate_parking_place(1, 50.0, &mut host),
        Some((0, 2))
    );
    assert_eq!(
        world.find_appropriate_parking_place(2, 50.0, &mut host),
        Some((0, 3))
    );
    assert_eq!(
        world.find_appropriate_parking_place(99, 0.0, &mut host),
        None
    );
    assert!(host.diagnostics.iter().any(|d| d.line == 4661));
    assert!(matches!(
        world.parking_random_free(&mut host),
        Some((0, 1..=3))
    ));

    // get_parking_info & get_parking_point_info set flags bits 1|4|8.
    let pinfo = world.get_parking_info(parked, &mut host).unwrap();
    assert_eq!(pinfo.parking_sort_key, 7);
    assert_eq!(pinfo.point_idx, 0);
    assert_eq!(pinfo.flags, 1 | 4 | 8);
    assert_eq!(pinfo.occupant, Some(parked));

    let pt_free = world.get_parking_point_info(0, 1, &mut host).unwrap();
    assert_eq!(pt_free.flags, 0);
    assert_eq!(pt_free.occupant, None);
}
