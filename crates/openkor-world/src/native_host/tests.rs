use crate::ai_driver::AiDriverHost;
use crate::catalog::{CAR_MODEL_RECORD_SIZE, CarModelDesc};
use crate::fleet::{MoverKind, SpawnMoverParams};
use crate::host::{
    HostNodeHandle, SceneFxEvent, SceneHost, SceneQueryHit, TruckHost, WorldEventItem,
};
use crate::ids::TruckCarId;
use crate::mp_sync::{MultiplayerRaceType, MultiplayerStartConfig};
use crate::native_scene::NativeSceneAdapter;
use crate::pl1_save::{PL1_STREAM_DEV_000, Pl1Profile};
use crate::player_view::VehicleHost;
use crate::resource_table::ModuleResState;
use crate::vehicle::VehicleKind;
use openkor_ai::host::{AiHost, FinishEventInfo};
use openkor_ai::ids::PlayerId;
use openkor_ai::world::types::{DriverVehicle, Present, TrashboxDescr, TrashboxKind};
use openkor_formats::cfbf::OpenMode;
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::{CopterItemRes76, KeyBindings376, SceneryCarRes156};
use openkor_math::{Mat3x4, Vec3};
use openkor_vfs::{MemoryVfs, Vfs};
use std::sync::Arc;

use super::ai_bridge::*;
use super::events::*;
use super::load_session::*;
use super::types::*;
use super::world_host::*;

#[test]
fn handle_present_changed_branches_and_removal_rules() {
    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);

    // Configure 2 scenery model slots (`obj_groups = [2, 0, 1, 2, 2, 2, 2, 2]`) so
    // `type_number(0)` -> `0` (row `200`) and `type_number(1)` -> `1` (row `201`).
    host.world.core.catalog.models.obj_groups = [2, 0, 1, 2, 2, 2, 2, 2];
    let mut m0 = CarModelDesc::from_wire_bytes(&[0u8; CAR_MODEL_RECORD_SIZE]).unwrap();
    m0.name = "box_a".to_owned();
    let mut m1 = CarModelDesc::from_wire_bytes(&[0u8; CAR_MODEL_RECORD_SIZE]).unwrap();
    m1.name = "cargo_b".to_owned();
    host.world.core.catalog.models.records = vec![m0, m1];

    host.world.ai.trashboxes = vec![
        TrashboxDescr {
            id: "tb0".to_owned(),
            model_name: "box_a".to_owned(),
            kind: TrashboxKind::Unknown,
            model_idx: 0,
            variant: 0,
            active_count: 0,
        },
        TrashboxDescr {
            id: "tb1".to_owned(),
            model_name: "cargo_b".to_owned(),
            kind: TrashboxKind::Unknown,
            model_idx: 1,
            variant: 0,
            active_count: 0,
        },
    ];

    // 1. Flag `16` (car/box) creates a `200xxx` scenery resource using `tb.model_idx = 0`.
    host.world.ai.presents.insert(
        1,
        Present {
            id: 1,
            category_flags: u32::MAX,
            state_flags: 16,
            trashbox_idx: 0,
            ..Present::default()
        },
    );
    host.env
        .handle_present_changed(&mut host.world.core, &mut host.world.ai, 1, true);
    let rid1 = host.world.ai.presents[&1].category_flags as i32;
    assert_eq!(rid1 / 1000, 201);
    assert!(host.env.resources.get(rid1).is_some());

    // 2. Flag `32 | 64` (loaded semitrailer) MUST hit branch `32` BEFORE `192` -> `101xxx` + mirrors `v.id0`.
    host.world.ai.presents.insert(
        2,
        Present {
            id: 2,
            category_flags: u32::MAX,
            state_flags: 32 | 64,
            trashbox_idx: -1,
            vehicle: Some(DriverVehicle {
                id0: u32::MAX,
                vehicle_descr_idx: 0,
                ..DriverVehicle::default()
            }),
            ..Present::default()
        },
    );
    host.env
        .handle_present_changed(&mut host.world.core, &mut host.world.ai, 2, true);
    let rid2 = host.world.ai.presents[&2].category_flags as i32;
    assert_eq!(rid2 / 1000, 101);
    assert_eq!(
        host.world.ai.presents[&2].vehicle.as_ref().unwrap().id0,
        rid2 as u32
    );

    // 3. Flag `192` (cargo) creates a `201xxx` scenery resource via `tb.model_idx = 1`.
    host.world.ai.presents.insert(
        3,
        Present {
            id: 3,
            category_flags: u32::MAX,
            state_flags: 64,
            trashbox_idx: 1,
            ..Present::default()
        },
    );
    host.env
        .handle_present_changed(&mut host.world.core, &mut host.world.ai, 3, true);
    let rid3 = host.world.ai.presents[&3].category_flags as i32;
    assert_eq!(
        rid3 / 1000,
        200 + host.world.core.catalog.models.type_number(1)
    );

    // 4. Re-adding with `res_id >= 0` refreshes entry size and clears `res_players` for `state_flags & 32`.
    host.env.res_players.insert(rid2, PlayerId::new(0));
    if let Some(e) = host.env.resources.get_mut(rid2) {
        e.size = 999_999;
    }
    host.env
        .handle_present_changed(&mut host.world.core, &mut host.world.ai, 2, true);
    assert!(!host.env.res_players.contains_key(&rid2));
    assert_ne!(host.env.resources.get(rid2).unwrap().size, 999_999);

    // 5. `added = false` removes `200xxx`/`201xxx` scenery entries, but KEEPS `101xxx` trailers.
    host.env
        .handle_present_changed(&mut host.world.core, &mut host.world.ai, 1, false);
    assert!(host.env.resources.get(rid1).is_none());

    host.env
        .handle_present_changed(&mut host.world.core, &mut host.world.ai, 2, false);
    assert!(host.env.resources.get(rid2).is_some());
}

#[test]
fn key_input_analog_axes_clamp_and_gamepad_toggle_updates_flags() {
    let mut inp = KeyInputState::default();
    assert_eq!(inp.steer_axis, 0.0);
    assert_eq!(inp.gas_axis, 0.0);
    assert_eq!(inp.brake_axis, 0.0);
    assert!(!inp.split_pedals);

    inp.set_analog_axes(2.5, -3.0, f32::NAN, true);
    assert_eq!(inp.steer_axis, 1.0);
    assert_eq!(inp.gas_axis, -1.0);
    assert_eq!(inp.brake_axis, 0.0);
    assert!(inp.split_pedals);

    inp.clear_analog_axes();
    assert_eq!(inp.steer_axis, 0.0);
    assert_eq!(inp.gas_axis, 0.0);
    assert!(!inp.split_pedals);

    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    assert!(!host.world.core.player_view.engine_key_auto_6d205c);
    assert!(!host.world.core.player_view.engine_key_cruise_6d2060);

    host.set_gamepad_analog_enabled(true);
    assert!(host.world.core.player_view.engine_key_auto_6d205c);
    assert!(host.world.core.player_view.engine_key_cruise_6d2060);

    host.set_gamepad_analog_enabled(false);
    assert!(!host.world.core.player_view.engine_key_auto_6d205c);
    assert!(!host.world.core.player_view.engine_key_cruise_6d2060);
}

#[test]
fn retail_last_weather_and_mounted_cluster_metadata_lifecycle() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game");
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&dir));
    let mut host = NativeWorldHost::new(vfs);
    host.start_new_game("TestDriver").unwrap();
    assert!(host.env.last_weather.is_none());

    let paths = host.env.scene.mounted_cluster_res_paths();
    assert!(
        paths
            .iter()
            .any(|&(_, p, is_base)| is_base && p.eq_ignore_ascii_case("COMMON/COMMON.RES")),
        "COMMON.RES must be marked base cluster: {paths:?}"
    );
    assert!(host.env.scene.common_cluster_id("trucks").is_some());
    assert!(host.env.scene.map_cluster_id("ap").is_some());

    // Retail `AnmObj_OnLoad` parity: static mines (`1090..1099`) and spikes (`2090..2099`)
    // in `ap.b3d` must be registered with `state == 0` and hidden until armed; radars (`3001`)
    // stay visible.
    let mine_id = 1090;
    let spike_id = 2090;
    let radar_id = 3001;
    assert!(host.env.world_items.contains_key(&mine_id));
    assert!(host.env.world_items.contains_key(&spike_id));
    assert!(host.env.world_items.contains_key(&radar_id));
    let mine_nid = NativeSceneAdapter::decode_node(host.env.world_items[&mine_id].node)
        .expect("static mine node linked");
    let spike_nid = NativeSceneAdapter::decode_node(host.env.world_items[&spike_id].node)
        .expect("static spike node linked");
    let radar_nid = NativeSceneAdapter::decode_node(host.env.world_items[&radar_id].node)
        .expect("static radar node linked");
    assert!(host.env.scene.graph.is_node_hidden(mine_nid));
    assert!(host.env.scene.graph.is_node_hidden(spike_nid));
    assert!(!host.env.scene.graph.is_node_hidden(radar_nid));

    // Arming a mine/spike reveals its node; detonating the mine transitions `1 -> 2` and hides
    // it again without affecting sibling mines.
    host.env.update_hazard_entry_state(mine_id, 1, false, false);
    host.env
        .update_hazard_entry_state(spike_id, 1, false, false);
    assert!(!host.env.scene.graph.is_node_hidden(mine_nid));
    assert!(!host.env.scene.graph.is_node_hidden(spike_nid));
    host.env.on_mine_explode(mine_id);
    assert_eq!(host.env.world_items[&mine_id].state, 2);
    assert!(host.env.scene.graph.is_node_hidden(mine_nid));
    assert!(!host.env.scene.graph.is_node_hidden(spike_nid));

    // Tick 0 initializes queue_tick -> 1; Tick 1 runs weather and populates `last_weather`.
    let _ = host.step_frame(16.666);
    let _ = host.step_frame(33.333);
    assert!(host.env.last_weather.is_some());

    // Failed quickload of a non-existent profile must leave the active world intact.
    assert!(
        host.load_save("__nonexistent_profile__.pl1", "quicksave")
            .is_err()
    );
    assert!(host.env.world_loaded);
    assert!(host.env.last_weather.is_some());
    assert!(host.env.scene.map_cluster_id("ap").is_some());

    host.unload_world();
    assert!(host.env.last_weather.is_none());
    assert!(host.env.scene.map_cluster_id("ap").is_none());
}

#[test]
fn traffic_light_cycles_and_player_offenses_trigger_police_law() {
    let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game");
    if !game_dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
    let mut host = NativeWorldHost::new(vfs);
    host.start_new_game("LawCheck").unwrap();
    let _ = host.step_frame(16.666);
    let _ = host.step_frame(33.333);

    // 1. `Eff_TrafficLight` cycles `traffic_light_state` (`0 -> 1`) and `TrafficLightKey0/1`.
    host.env.clock.main_view_time = 2.0; // ph = 0 -> state 0, key0=0, key1=3
    host.step_traffic_light_and_radars();
    assert_eq!(host.env.traffic_light_state, Some(0));
    let k0 = NativeSceneAdapter::decode_node(
        host.env
            .scene
            .find_node(HostNodeHandle::NULL, "TrafficLightKey0"),
    )
    .unwrap();
    assert_eq!(host.env.scene.graph.selected_switch(k0), 0);

    host.env.clock.main_view_time = 16.0; // ph = 6 -> state 1, key0=3, key1=0
    host.step_traffic_light_and_radars();
    assert_eq!(host.env.traffic_light_state, Some(1));
    assert_eq!(host.env.scene.graph.selected_switch(k0), 3);

    // 2. Speed radar approach (`case 30, b == -1`) sets radar detector `player_dist_20952 = 0.5`.
    let pcar = host
        .world
        .core
        .player_view
        .validated_player_car(&host.world.core.vehicles)
        .unwrap();
    let pl = host.world.core.vehicles.get(pcar).unwrap().player.unwrap();
    let cab_id = host.world.core.vehicles.get(pcar).unwrap().cab.unwrap();
    let body_id = host.world.core.vehicles.get(pcar).unwrap().body;
    let m = host.world.core.fleet.get(body_id).unwrap().item.mat500.m;
    let radar_approach = WorldEventItem {
        a: 30,
        b: -1,
        has_data: true,
        data: [60.0, m[3], m[4], m[5]],
    };
    host.handle_player_world_event(pcar, &m, &radar_approach);
    assert!(
        (host
            .world
            .core
            .vehicles
            .get(pcar)
            .unwrap()
            .sync
            .player_dist_20952
            - 0.5)
            .abs()
            < 1e-6
    );

    // 3. Speeding past active radar `3001` (`lim = 120 km/h > 60 km/h`) fines player and arms 3s cooldown.
    let money_before = host.world.ai.players[&pl].money;
    host.world
        .core
        .cabs
        .get_mut(cab_id)
        .unwrap()
        .snap
        .saved_proj_speed_13100 = 33.4; // ~120 km/h
    let radar_fire = WorldEventItem {
        a: 30,
        b: 3001,
        has_data: true,
        data: [60.0, m[3], m[4], m[5]],
    };
    host.handle_player_world_event(pcar, &m, &radar_fire);
    assert_eq!(host.env.world_items[&3001].state, 1);
    assert!(
        host.world.ai.players[&pl].money < money_before,
        "speed camera must fine speeding player"
    );
    // 3s cooldown expires -> radar resets to state 0.
    host.env.clock.main_view_time += 4.0;
    host.step_traffic_light_and_radars();
    assert_eq!(host.env.world_items[&3001].state, 0);

    host.unload_world();
}

#[test]
fn retail_tree_line_node_and_falling_tree_physics_on_retail_world() {
    let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game");
    if !game_dir.join("TRUCK.INI").is_file() || !game_dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
    let mut host = NativeWorldHost::new(vfs);
    host.boot_assets().expect("boot");
    host.start_new_game("TreeTest").expect("start_new_game");
    host.step_frame(0.0);
    host.step_frame(33.333);

    // 1. Verify `LineNode_Create` attached `"sharpTerrainTree"` colliders on mounted `ap.b3d`.
    let ap_cid = host
        .env
        .scene
        .map_cluster_id("ap")
        .expect("ap cluster mounted");
    let (tree_nid, tree_room, tree_base, tree_rad) = host
        .env
        .scene
        .graph
        .nodes()
        .iter()
        .find_map(|n| {
            let openkor_scene::SceneNodeKind::Callback { test_fn, info, .. } = &n.kind else {
                return None;
            };
            if n.alive
                && n.cluster == ap_cid
                && test_fn == "$$TreeGenerator1"
                && (info.a & 2) != 0
                && n.sphere.radius > 1.0
            {
                let room = NativeSceneAdapter::encode_node(host.env.scene.graph.node_root(n.id));
                Some((n.id, room, n.sphere.center, n.sphere.radius))
            } else {
                None
            }
        })
        .expect("ap.b3d must have knockable $$TreeGenerator1 trees");
    assert!(
        host.env.scene.has_tree_line_node(tree_nid),
        "knockable $$TreeGenerator1 tree must have a sharpTerrainTree LineNode"
    );

    let sharp_groups = host.env.scene.query_sharp_points(tree_room, tree_base, 3.0);
    let tree_handle = NativeSceneAdapter::encode_node(tree_nid);
    let matched = sharp_groups.iter().find(|g| {
        g.message
            .as_ref()
            .is_some_and(|m| m.msg == 2 && m.kind == 2 && m.target_handle == tree_handle)
    });
    assert!(
        matched.is_some(),
        "query_sharp_points around knockable tree must return kind=2 message pointing to tree_nid"
    );

    // 2. Low-impulse hit (`|impulse| / radius <= 15000`) must NOT knock the tree down.
    let weak_impulse = Vec3::new(10_000.0 * tree_rad, 0.0, 0.0);
    host.env.on_sign_swing(tree_handle, weak_impulse);
    host.drain_pending_tree_knocks();
    assert!(
        host.env.falling_trees.is_empty(),
        "impulse below Ratio_Over15000 must leave tree standing"
    );
    assert!(host.env.scene.has_tree_line_node(tree_nid));
    assert_eq!(
        host.env.ui_events.pending_tree_swings.len(),
        1,
        "light hit below Ratio_Over15000 must queue a presentation-only Sign_Swing sway impulse"
    );
    assert_eq!(
        host.env.ui_events.pending_tree_swings[0].tree_node,
        tree_nid
    );

    // 3. Place player truck right next to the tree with 20 m/s saved velocity and apply
    //    high-impulse hit (`|impulse| / radius > 15000`) -> spawns real `MoverKind::FallingTree`.
    let pcar = host
        .world
        .core
        .player_view
        .validated_player_car(&host.world.core.vehicles)
        .expect("player car");
    let pbody = host.world.core.vehicles.get(pcar).unwrap().body;
    if let Some(b) = host.world.core.fleet.get_mut(pbody) {
        b.item.mat500 = Mat3x4::translation(tree_base + Vec3::new(-2.0, 0.0, 1.0));
        b.item.mat596 = b.item.mat500.inverse();
        b.item.saved_vel_452 = [20.0, 0.0, 0.0];
    }
    let strong_impulse = Vec3::new(20_000.0 * tree_rad, 0.0, 0.0);
    host.env.on_sign_swing(tree_handle, strong_impulse);
    host.drain_pending_tree_knocks();

    assert!(
        !host.env.scene.has_tree_line_node(tree_nid),
        "knocked tree collider must be detached"
    );
    assert!(
        host.env.scene.graph.is_node_hidden(tree_nid),
        "static $$TreeGenerator1 node must be hidden once handed to FallingTree"
    );
    assert_eq!(host.env.falling_trees.len(), 1);
    let (&ft_mover, &ft_vis) = host.env.falling_trees.iter().next().unwrap();
    assert_eq!(ft_vis.tree_node, tree_nid);
    let crashes = host.env.drain_tree_crashes();
    assert_eq!(crashes.len(), 1);

    // 4. Step `ftree_run` via `step_free_movers` and verify the FallingTree physically topples!
    let up_z_before = host.world.core.fleet.get(ft_mover).unwrap().item.mat500.m[8];
    for i in 0..90 {
        host.env
            .clock
            .begin_frame(66.666 + f64::from(i) * 33.333, false);
        host.step_free_movers();
    }
    let up_z_after = host.world.core.fleet.get(ft_mover).unwrap().item.mat500.m[8];
    assert!(
        up_z_after < up_z_before - 0.15,
        "FallingTree MovingBody must tilt under ftree_run: before={up_z_before} after={up_z_after}"
    );

    // 5. Verify dynamic `Car_546ad0` bound `hit_switch` on player vehicle's Instance node.
    let (p_inst, _) = host.env.scene.mover_nodes(pbody).expect("player inst");
    assert!(
        host.env.scene.graph.instance_hit_switch(p_inst).is_some(),
        "player vehicle Instance must have dynamic CollisionKey hit_switch bound by car_546ad0"
    );

    host.unload_world();
}

#[test]
fn retail_start_options_match_boot_assets_formulas() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);

    // Retail defaults (`trafs=50`, `days=50`, `weats=60`, Simulator)
    host.apply_retail_start_options(false, 50, 50, 60);
    assert!(host.env.input.full_sim_enabled);
    assert!((host.env.traffic_scale - 0.50).abs() < 1e-9);
    assert!((host.env.wave_scale - 0.60).abs() < 1e-9);
    assert!((host.env.start_day_scaled - 0.15).abs() < 1e-9);
    assert!((host.env.day_len - 0.27).abs() < 1e-9);

    // Minimum bounds (`0, 0, 0`, Arcade)
    host.apply_retail_start_options(true, 0, 0, 0);
    assert!(!host.env.input.full_sim_enabled);
    assert_eq!(host.env.traffic_scale, 0.0);
    assert_eq!(host.env.wave_scale, 0.0);
    assert_eq!(host.env.start_day_scaled, 0.0);
    assert!((host.env.day_len - 0.02).abs() < 1e-9);

    // Maximum bounds (`100, 100, 100`)
    host.apply_retail_start_options(false, 100, 100, 100);
    assert!((host.env.traffic_scale - 1.0).abs() < 1e-9);
    assert!((host.env.wave_scale - 1.0).abs() < 1e-9);
    assert!((host.env.start_day_scaled - 0.25).abs() < 1e-9);
    assert!((host.env.day_len - 0.52).abs() < 1e-9);
}

#[test]
fn load_profile_bindings_resets_defaults_when_stream_missing() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    host.env.input.bindings.primary_keys[1] = i32::from(b'J');
    host.load_profile_bindings("nonexistent_driver.pl1")
        .unwrap();
    let defaults = KeyInputState::retail_default_bindings();
    assert_eq!(
        host.env.input.bindings.primary_keys[1], defaults.primary_keys[1],
        "switching to a profile without $dev_000 must reset to retail defaults"
    );
    assert_eq!(host.env.input.bindings.primary_keys[1], 0x25);
    assert_eq!(host.env.input.bindings.primary_keys[5], 0x41); // 'A' = gear up / forward
    assert_eq!(host.env.input.bindings.primary_keys[6], 0x5A); // 'Z' = gear down / reverse
    // Default bindings expose compact keyboard secondary alternates.
    for (slot, primary, compact_alt) in openkor_formats::wire::truck::COMPACT_ALT_BINDINGS {
        assert_eq!(
            host.env.input.bindings.primary_keys[slot],
            i32::from(primary)
        );
        assert_eq!(
            host.env.input.bindings.secondary_keys[slot],
            i32::from(compact_alt)
        );
        host.env.input.clear_keys();
        host.env.input.set_key(usize::from(compact_alt), true);
        assert_eq!(host.env.input.action_pressed(slot as i32), 1);
        host.env.input.clear_keys();
        host.env.input.set_key(usize::from(primary), true);
        assert_eq!(host.env.input.action_pressed(slot as i32), 1);
    }
}

#[test]
fn load_profile_bindings_compact_fallback_secondary_only_and_empty_reset() {
    use crate::pl1_save::Pl1DeviceBindings;
    use openkor_formats::wire::truck::{COMPACT_ALT_BINDINGS, NamedStreamHdr256};

    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    // 1. Legacy retail `.pl1` with all `-1` secondary_keys gains compact alternates in memory
    //    without mutating the `.pl1` bytes on disk.
    let mut legacy_kb = KeyInputState::retail_default_bindings();
    legacy_kb.secondary_keys.fill(-1);
    let prof = Pl1Profile::create(Arc::clone(&vfs) as Arc<dyn Vfs>, "legacy.pl1").unwrap();
    let mut hdr = NamedStreamHdr256::default();
    hdr.name[..8].copy_from_slice(b"Keyboard");
    prof.write_device_bindings(
        PL1_STREAM_DEV_000,
        &Pl1DeviceBindings {
            raw_header: hdr.clone(),
            bindings: legacy_kb,
        },
    )
    .unwrap();
    let bytes_before = vfs.read("legacy.pl1").unwrap();

    let mut host = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
    host.load_profile_bindings("legacy.pl1").unwrap();
    for (slot, _, compact_alt) in COMPACT_ALT_BINDINGS {
        assert_eq!(
            host.env.input.bindings.secondary_keys[slot],
            i32::from(compact_alt)
        );
    }
    assert_eq!(
        vfs.read("legacy.pl1").unwrap(),
        bytes_before,
        "loading a legacy .pl1 must never mutate disk"
    );

    // 2. Secondary-only profile (all primary_keys == -1) is preserved instead of discarded.
    let mut sec_only = KeyBindings376 {
        primary_keys: [-1; 47],
        secondary_keys: [-1; 47],
    };
    sec_only.secondary_keys[33] = 0xBB; // '='
    let prof_sec = Pl1Profile::create(Arc::clone(&vfs) as Arc<dyn Vfs>, "sec_only.pl1").unwrap();
    prof_sec
        .write_device_bindings(
            PL1_STREAM_DEV_000,
            &Pl1DeviceBindings {
                raw_header: hdr.clone(),
                bindings: sec_only,
            },
        )
        .unwrap();
    host.load_profile_bindings("sec_only.pl1").unwrap();
    assert_eq!(host.env.input.bindings.primary_keys[33], -1);
    assert_eq!(host.env.input.bindings.secondary_keys[33], 0xBB);

    // 3. Empty/all-unbound `$dev_000` (and missing `$dev_000`) resets cleanly to defaults.
    let empty_kb = KeyBindings376 {
        primary_keys: [-1; 47],
        secondary_keys: [-1; 47],
    };
    let prof_empty = Pl1Profile::create(Arc::clone(&vfs) as Arc<dyn Vfs>, "empty.pl1").unwrap();
    prof_empty
        .write_device_bindings(
            PL1_STREAM_DEV_000,
            &Pl1DeviceBindings {
                raw_header: hdr,
                bindings: empty_kb,
            },
        )
        .unwrap();
    host.load_profile_bindings("empty.pl1").unwrap();
    assert_eq!(
        host.env.input.bindings,
        KeyInputState::retail_default_bindings()
    );

    host.env.input.bindings.primary_keys[1] = i32::from(b'J');
    host.env.input.apply_loaded_bindings(None);
    assert_eq!(
        host.env.input.bindings,
        KeyInputState::retail_default_bindings()
    );

    // 4. Corrupt `.pl1` file returns an error AND still resets stale custom bindings to defaults.
    vfs.write("corrupt.pl1", b"not a valid CFBF file").unwrap();
    host.env.input.bindings.primary_keys[1] = i32::from(b'J');
    assert!(host.load_profile_bindings("corrupt.pl1").is_err());
    assert_eq!(
        host.env.input.bindings,
        KeyInputState::retail_default_bindings(),
        "corrupt .pl1 must reset stale bindings to defaults instead of leaking previous driver"
    );
}

#[test]
fn mine_explosion_captures_world_pos_before_detach_and_clears_on_unload() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let (inst, _xform) = host.env.scene.graph.spawn_dynamic_instance(
        openkor_scene::ClusterId(0),
        "anmobj0001_test",
        Mat3x4::translation(Vec3::new(125.0, -40.0, 3.5)),
        None,
        openkor_scene::BoundingSphere::new(Vec3::ZERO, 2.0),
        None,
    );
    let node_handle = NativeSceneAdapter::encode_node(inst);
    host.env.scene.bind_static_mine_node(node_handle, 1007);
    host.env.world_items.insert(
        1007,
        InteractiveWorldItem {
            resource_id: 1007,
            item_id: 1,
            kind: 1,
            is_local: 1,
            state: 1,
            lit_mask: 0,
            trigger_time: 0.0,
            mod_name: String::new(),
            item_name: "anmobj0001_test".to_owned(),
            node: node_handle,
        },
    );

    host.env.on_mine_explode(1007);
    assert_eq!(host.env.mine_explosion_count, 1);
    assert_eq!(host.env.world_items[&1007].state, 2);
    assert_eq!(host.env.ui_events.pending_mine_explosions.len(), 1);
    let pos = host.env.ui_events.pending_mine_explosions[0].pos;
    assert!(
        (pos.x - 125.0).abs() < 1e-4 && (pos.y + 40.0).abs() < 1e-4 && (pos.z - 3.5).abs() < 1e-4
    );
    assert!(host.env.scene.mine_world_position(1007).is_none());

    host.unload_world();
    assert!(host.env.ui_events.pending_mine_explosions.is_empty());
}

#[test]
fn unload_world_destroys_falling_tree_movers_and_scene_nodes() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let mid = host.world.core.spawn_mover(
        &SpawnMoverParams {
            kind: MoverKind::FallingTree,
            host_node: HostNodeHandle::NULL,
            room: HostNodeHandle::NULL,
            parent_mat: Mat3x4::IDENTITY,
            local_mat: Mat3x4::IDENTITY,
            scale: 1.0,
            net_id: 0,
            resource_id: 0,
            preallocated_object_id: None,
            node_name: "falling_tree_test".to_owned(),
            resource_cluster_name: String::new(),
        },
        &mut host.env,
    );
    let host_node = host.env.scene.spawn_mover_node(
        mid,
        "falling_tree_test",
        None,
        HostNodeHandle::NULL,
        Mat3x4::IDENTITY,
        2.0,
    );
    let inst = NativeSceneAdapter::decode_node(host_node).expect("mover inst node");
    host.env.falling_trees.insert(
        mid,
        FallingTreeVisual {
            cluster: openkor_scene::ClusterId(0),
            tree_node: inst,
            flags: 0,
            height: 8.0,
        },
    );
    assert!(host.env.scene.mover_nodes(mid).is_some());
    assert!(host.env.scene.graph.node(inst).is_some());

    host.unload_world();
    assert!(host.env.falling_trees.is_empty());
    assert!(host.world.core.fleet.get(mid).is_none());
    assert!(host.env.scene.mover_nodes(mid).is_none());
    assert!(host.env.scene.graph.node(inst).is_none());
}

#[test]
fn delivery_receipt_is_suppressed_when_player_has_0x4000_flag() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let pid = PlayerId::new(1);
    let mut player = openkor_ai::world::types::Player::new(pid, "TestDriver");
    player.kind = 1;
    player.flags = 0x4000;
    host.world.ai.players.insert(pid, player);
    let fin = FinishEventInfo {
        flags: 0,
        sum: 1000.0,
        price: 1000.0,
        integrity: 1.0,
        ..FinishEventInfo::default()
    };
    host.env
        .record_player_finish_event(&mut host.world.ai, pid, Some(&fin));
    assert!(
        host.env.ui_events.pending_notices.is_empty(),
        "delivery receipt must be suppressed when p_flags & 0x4000 != 0"
    );
    host.world.ai.players.get_mut(&pid).unwrap().flags = 0;
    host.env
        .record_player_finish_event(&mut host.world.ai, pid, Some(&fin));
    assert_eq!(host.env.ui_events.pending_notices.len(), 1);
}

#[test]
fn presentation_fx_queues_are_bounded_zero_rng_and_clear_on_unload() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let rng_before = host.env.rng_state;
    assert!(host.env.wheel_spray_enabled());
    for i in 0..300 {
        let p = Vec3::new(i as f32, 1.0, 0.2);
        let hit = SceneQueryHit {
            point: p,
            normal: Vec3::new(0.0, 0.0, 1.0),
            ..SceneQueryHit::default()
        };
        host.env.on_trail_follow(i & 3, 0.4, (i & 1) as i32, &hit);
        host.env.on_skid_fx(p, Vec3::new(5.0, 0.0, 0.0));
        host.env.on_crash_burst(
            p,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            2,
            0.5,
        );
        host.env
            .on_wheel_spray(p, Vec3::new(0.0, -1.0, 0.3), 1.5, (i & 1) != 0);
        host.env.on_fx_event(SceneFxEvent::DebrisBurst {
            pos: p,
            normal: Vec3::new(0.0, 0.0, 1.0),
            vel: Vec3::new(2.0, 0.0, 3.0),
            size: 0.4,
            count: 6,
            speed: 4.0,
            kind: 1,
        });
    }
    assert_eq!(host.env.rng_state, rng_before);
    assert_eq!(host.env.ui_events.pending_trails.len(), 256);
    assert_eq!(host.env.ui_events.pending_debris.len(), 64);
    assert_eq!(host.env.ui_events.pending_wheel_sprays.len(), 128);
    assert_eq!(host.env.ui_events.pending_skid_fx.len(), 64);
    assert_eq!(host.env.ui_events.pending_crash_bursts.len(), 64);

    host.unload_world();
    assert!(host.env.ui_events.pending_trails.is_empty());
    assert!(host.env.ui_events.pending_debris.is_empty());
    assert!(host.env.ui_events.pending_wheel_sprays.is_empty());
    assert!(host.env.ui_events.pending_skid_fx.is_empty());
    assert!(host.env.ui_events.pending_crash_bursts.is_empty());
}

#[test]
fn road_discovery_and_periodic_ai_maintenance_work() {
    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);

    // 1. `on_road_discovered` sets `map_roads_dirty` through both Borrowed and Split AI hosts.
    assert!(!host.env.ui_events.map_roads_dirty);
    let deferred = {
        let mut ai_host = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
        ai_host.on_road_discovered(1, 42);
        ai_host.deferred
    };
    host.env
        .flush_deferred_ai(&mut host.world.core, &mut host.world.ai, deferred);
    assert!(host.env.ui_events.map_roads_dirty);
    host.env.ui_events.map_reveal = true;
    host.unload_world();
    assert!(!host.env.ui_events.map_roads_dirty);
    assert!(!host.env.ui_events.map_reveal);

    // 2. `step_periodic_ai_maintenance` refuels & repairs AI cabs on `(int)t % 60 == 0`
    //    while skipping non-60s ticks and leaving the player cab untouched.
    let spawn_test_car =
        |host: &mut NativeWorldHost, rid: i32| -> (TruckCarId, crate::ids::CabId) {
            let body = host.world.core.spawn_mover(
                &SpawnMoverParams {
                    kind: MoverKind::VehicleBody,
                    host_node: HostNodeHandle::NULL,
                    room: HostNodeHandle::NULL,
                    parent_mat: Mat3x4::IDENTITY,
                    local_mat: Mat3x4::IDENTITY,
                    scale: 1.0,
                    net_id: 0,
                    resource_id: rid,
                    preallocated_object_id: None,
                    node_name: format!("test_car_{rid}"),
                    resource_cluster_name: String::new(),
                },
                &mut host.env,
            );
            let cab = host.world.core.cabs.spawn_cab(
                HostNodeHandle::NULL,
                Mat3x4::IDENTITY,
                0,
                Mat3x4::IDENTITY,
                Some(body),
                &host.world.core.catalog,
                &mut host.world.core.histories,
                &host.world.core.startup,
                &mut host.env,
            );
            if let Some(c) = host.world.core.cabs.get_mut(cab) {
                c.wear.ramps[1].set_range(0, 0.0, 200.0, 1.0);
                c.wear.ramps[1].set_value(25.0);
                c.wear.ramps[2].set_position(0.2);
                c.wear.ramps[3].set_position(0.3);
            }
            let cid = host
                .world
                .core
                .vehicles
                .spawn_vehicle(crate::vehicle::SpawnVehicleParams {
                    kind: VehicleKind::Standard,
                    body,
                    cab: Some(cab),
                    cab_dispatch: crate::vehicle::CabDispatchKind::PhysicsOnly,
                    car_type: 0,
                    resource_id: rid,
                });
            host.env.res_to_car.insert(rid, cid);
            (cid, cab)
        };

    let (player_cid, player_cab) = spawn_test_car(&mut host, 100);
    let (ai_cid, ai_cab) = spawn_test_car(&mut host, 101);
    host.world.core.player_view.player_car = Some(player_cid);
    let pid1 = PlayerId::from_raw(1).unwrap();
    let mut p_pl = openkor_ai::world::types::Player::new(pid1, "Player");
    p_pl.vr_id = 100;
    host.world.ai.players.insert(pid1, p_pl);
    let pid2 = PlayerId::from_raw(2).unwrap();
    let mut ai_pl = openkor_ai::world::types::Player::new(pid2, "AI");
    ai_pl.vr_id = 101;
    host.world.ai.players.insert(pid2, ai_pl);

    // Off-minute tick (31 s): no refuel/repair.
    host.env.clock.main_view_time = 31.5;
    host.step_periodic_ai_maintenance();
    assert!((host.world.core.cabs.get(ai_cab).unwrap().wear.ramps[1].value() - 25.0).abs() < 1e-3);

    // On-minute tick (60 s): AI cab refueled to 200 and ramps[2..=3] = 1.0; player untouched!
    host.env.clock.main_view_time = 60.0;
    host.step_periodic_ai_maintenance();
    let ai_c = host.world.core.cabs.get(ai_cab).unwrap();
    assert!((ai_c.wear.ramps[1].value() - 200.0).abs() < 1e-3);
    assert!((ai_c.wear.ramps[2].position() - 1.0).abs() < 1e-3);
    assert!((ai_c.wear.ramps[3].position() - 1.0).abs() < 1e-3);
    let pl_c = host.world.core.cabs.get(player_cab).unwrap();
    assert!((pl_c.wear.ramps[1].value() - 25.0).abs() < 1e-3);
    assert_ne!(player_cid, ai_cid);
}

#[test]
fn scenery_parked_car_binds_visual_model_instead_of_hit_hull() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let clu = host.env.scene.graph.add_empty_cluster("trucks");
    let vis_id = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: clu,
        alive: true,
        name: "PBmwM5".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::new(Vec3::ZERO, 2.5),
        slots: vec![Vec::new()],
        kind: openkor_scene::SceneNodeKind::NamedGroup {
            target_ref: "hit_PBmwM5".to_owned(),
            target_node: None,
        },
    });
    let hit_id = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: clu,
        alive: true,
        name: "hit_PBmwM5".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::new(Vec3::ZERO, 2.5),
        slots: vec![Vec::new()],
        kind: openkor_scene::SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    });
    let room_id = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: clu,
        alive: true,
        name: "room_ap_001".to_owned(),
        raw_kind: 19,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::new(Vec3::ZERO, 50.0),
        slots: vec![Vec::new()],
        kind: openkor_scene::SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });
    host.env.scene.graph.resolve_links();
    let mut desc_model = crate::catalog::CarModelDesc::from_wire_bytes(
        &[0u8; crate::catalog::CAR_MODEL_RECORD_SIZE],
    )
    .expect("zeroed CarModelDesc");
    desc_model.name = "PBmwM5".to_owned();
    desc_model.base_mat = Mat3x4::IDENTITY.m;
    desc_model.init_mat = Mat3x4::IDENTITY.m;
    host.world.core.catalog.models.records.clear();
    host.world.core.catalog.models.records.push(desc_model);
    host.world.core.catalog.models.obj_groups = [1, 0, 1, 1, 1, 1, 1, 1];
    host.load_scenery_collision_from_scene();
    assert_eq!(host.env.scenery_model_nodes[0], Some(vis_id));
    assert_ne!(host.env.scenery_model_nodes[0], Some(hit_id));

    let type_num = host.world.core.catalog.models.type_number(0);
    assert!(type_num >= 0);
    let mut desc = SceneryCarRes156 {
        car_type_num: type_num,
        mat: Mat3x4::IDENTITY.m,
        ..Default::default()
    };
    write_cstr_bytes(&mut desc.room_name, "room_ap_001");
    write_cstr_bytes(&mut desc.model_name, "PBmwM5");
    let _ = host.env.resources.ensure_row(201);
    let _ = host.env.resources.create_entry(201_000, "ap");
    let _ = host.env.resources.set_data(201_000, "ap", desc.to_bytes());
    host.env
        .game_create_object(&mut host.world.core, &mut host.world.ai, 201_000, true);
    let &mover = host
        .env
        .res_to_mover
        .get(&201_000)
        .expect("parked car mover spawned");
    let (_, target_model) = host
        .env
        .scene
        .mover_nodes(mover)
        .expect("mover scene node bound");
    assert_eq!(target_model, Some(vis_id));
    assert_ne!(room_id, vis_id);
}

#[test]
fn gas_station_pump_explosion_chain_reaction_switches_instance_and_disables_refuel() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let c = openkor_scene::ClusterId(0);

    // Shared `AnmObj0004` prototype with `BenzoKey` (slot 0 = refuel trigger a=14),
    // `Benzo0Key`, `Benzo1Key`, `Benzo2Key`.
    let refuel_trig = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: c,
        alive: true,
        name: "benzo_event".to_owned(),
        raw_kind: 13,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::default(),
        slots: Vec::new(),
        kind: openkor_scene::SceneNodeKind::Trigger {
            shape: openkor_scene::SceneShape::SphereInside {
                center: Vec3::ZERO,
                radius: 25.0,
            },
            info: openkor_formats::b3d::B3dInts3 {
                a: 14,
                b: 0,
                values: Vec::new(),
            },
        },
    });
    let make_sw =
        |g: &mut openkor_scene::SceneGraph, name: &str, slot0: Vec<openkor_scene::NodeId>| {
            g.insert_node(openkor_scene::SceneNode {
                id: openkor_scene::NodeId(0),
                cluster: c,
                alive: true,
                name: name.to_owned(),
                raw_kind: 21,
                parent: None,
                flags: 0,
                sphere: openkor_scene::BoundingSphere::default(),
                slots: vec![slot0, Vec::new()],
                kind: openkor_scene::SceneNodeKind::Switch {
                    active_slot: 0,
                    refer_target: None,
                    refer_node: None,
                },
            })
        };
    let benzo_key = make_sw(&mut host.env.scene.graph, "BenzoKey", vec![refuel_trig]);
    let benzo0_key = make_sw(&mut host.env.scene.graph, "Benzo0Key", Vec::new());
    let benzo1_key = make_sw(&mut host.env.scene.graph, "Benzo1Key", Vec::new());
    let benzo2_key = make_sw(&mut host.env.scene.graph, "Benzo2Key", Vec::new());
    let proto = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: c,
        alive: true,
        name: "AnmObj0004".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::default(),
        slots: vec![vec![benzo_key, benzo0_key, benzo1_key, benzo2_key]],
        kind: openkor_scene::SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    });
    let (inst_a, _) = host.env.scene.graph.spawn_dynamic_instance(
        c,
        "anmobj0004031",
        Mat3x4::translation(Vec3::new(100.0, 200.0, 0.0)),
        Some(proto),
        openkor_scene::BoundingSphere::default(),
        None,
    );
    let (inst_b, _) = host.env.scene.graph.spawn_dynamic_instance(
        c,
        "anmobj0004032",
        Mat3x4::translation(Vec3::new(500.0, 200.0, 0.0)),
        Some(proto),
        openkor_scene::BoundingSphere::default(),
        None,
    );
    let benzo_num_a = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: c,
        alive: true,
        name: "benzo_number".to_owned(),
        raw_kind: 14,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::default(),
        slots: Vec::new(),
        kind: openkor_scene::SceneNodeKind::Trigger {
            shape: openkor_scene::SceneShape::SphereInside {
                center: Vec3::new(100.0, 200.0, 0.0),
                radius: 25.0,
            },
            info: openkor_formats::b3d::B3dInts3 {
                a: 32,
                b: 4031,
                values: Vec::new(),
            },
        },
    });
    let room_id = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: c,
        alive: true,
        name: "room_ac_001".to_owned(),
        raw_kind: 19,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::default(),
        slots: vec![vec![inst_a, inst_b, benzo_num_a]],
        kind: openkor_scene::SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });
    for (res_id, name, nid) in [
        (4031, "anmobj0004031", inst_a),
        (4032, "anmobj0004032", inst_b),
    ] {
        let _ = host.env.resources.ensure_row(4);
        let _ = host.env.resources.create_entry(res_id, "ac");
        let mut d = CopterItemRes76 {
            id: res_id,
            extra: 0,
            is_local_or_net: 1,
            ..Default::default()
        };
        write_cstr_bytes(&mut d.mod_name, "room_ac_001");
        write_cstr_bytes(&mut d.item_name, name);
        let _ = host.env.resources.set_data(res_id, "ac", d.to_bytes());
        host.env.world_items.insert(
            res_id,
            InteractiveWorldItem {
                kind: 4,
                resource_id: res_id,
                item_id: res_id,
                state: 0,
                lit_mask: 0,
                is_local: 1,
                trigger_time: 0.0,
                mod_name: "room_ac_001".to_owned(),
                item_name: name.to_owned(),
                node: NativeSceneAdapter::encode_node(nid),
            },
        );
    }

    // Before impact: refuel trigger `a=14` is active on station A.
    let room_h = NativeSceneAdapter::encode_node(room_id);
    let pos_a = Vec3::new(100.0, 200.0, 0.0);
    assert!(
        host.env
            .scene
            .graph
            .probe_walk(room_id, pos_a)
            .iter()
            .any(|m| m.a == 14)
    );

    // Hit pump 0 at station A -> matches Event 32 (4031), returns `was_unlit = true`.
    assert!(host.env.on_gate_passed(room_h, pos_a, 0));
    // Duplicate hit while exploding returns false.
    assert!(!host.env.on_gate_passed(room_h, pos_a, 1));

    // First 3 ticks: pump 0 detonates immediately, then after 3 ticks marks `lit_mask = 0b01`
    // (burning) and flips `BenzoKey -> 1`, `Benzo0Key -> 1` on station A only!
    for _ in 0..3 {
        host.env.step_gas_station_explosions(1.0 / 30.0);
    }
    assert_eq!(host.env.ui_events.pending_gas_pump_explosions.len(), 1);
    let p0 = host.env.ui_events.pending_gas_pump_explosions[0].pos;
    assert!((p0.x - 91.0).abs() < 1e-3 && (p0.y - 201.0).abs() < 1e-3);
    assert_eq!(host.env.world_items[&4031].lit_mask, 0b01);
    assert_eq!(host.env.world_items[&4032].lit_mask, 0);
    // Station A refuel `a=14` is now disabled, while Station B remains intact!
    assert!(
        !host
            .env
            .scene
            .graph
            .probe_walk(room_id, pos_a)
            .iter()
            .any(|m| m.a == 14)
    );
    assert!(
        host.env
            .scene
            .graph
            .probe_walk(room_id, Vec3::new(500.0, 200.0, 0.0))
            .iter()
            .any(|m| m.a == 14)
    );

    // Step 12 seconds -> all 3 pumps detonate and spawn 6 lingering fire columns (`mnFire`).
    for _ in 0..360 {
        host.env.step_gas_station_explosions(1.0 / 30.0);
    }
    assert_eq!(host.env.ui_events.pending_gas_pump_explosions.len(), 3);
    assert_eq!(host.env.ui_events.pending_gas_pump_fires.len(), 6);
    assert_eq!(host.env.world_items[&4031].lit_mask, 0b01_01_01);

    // Step 100 seconds -> all 3 `BenzoNotify` timers expire -> burned out `0b11_11_11` (`0x3F`).
    for _ in 0..200 {
        host.env.step_gas_station_explosions(0.5);
    }
    assert_eq!(host.env.world_items[&4031].lit_mask, 0x3F);
    assert!(host.env.active_gas_explosions.is_empty());

    // Mid-explosion unload: trigger station B, unload it from `world_items` after 1 tick,
    // verify remaining pumps persist `lit_mask` into `resources` with ZERO ghost FX events,
    // and `unload_world` resets `fx_rng_state`.
    let pos_b = Vec3::new(500.0, 200.0, 0.0);
    let benzo_num_b = host.env.scene.graph.insert_node(openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: c,
        alive: true,
        name: "benzo_number_b".to_owned(),
        raw_kind: 14,
        parent: Some(room_id),
        flags: 0,
        sphere: openkor_scene::BoundingSphere::default(),
        slots: Vec::new(),
        kind: openkor_scene::SceneNodeKind::Trigger {
            shape: openkor_scene::SceneShape::SphereInside {
                center: pos_b,
                radius: 25.0,
            },
            info: openkor_formats::b3d::B3dInts3 {
                a: 32,
                b: 4032,
                values: Vec::new(),
            },
        },
    });
    host.env.scene.graph.node_mut(room_id).unwrap().slots[0].push(benzo_num_b);
    host.env.ui_events.clear_transient_fx();
    assert!(host.env.on_gate_passed(room_h, pos_b, 0));
    host.env.world_items.remove(&4032);
    for _ in 0..400 {
        host.env.step_gas_station_explosions(0.5);
    }
    assert!(host.env.ui_events.pending_gas_pump_explosions.is_empty());
    assert!(host.env.ui_events.pending_gas_pump_fires.is_empty());
    let saved = host.env.resources.get(4032).unwrap();
    let saved_mask =
        i32::from_le_bytes([saved.data[4], saved.data[5], saved.data[6], saved.data[7]]);
    assert_eq!(saved_mask, 0x3F);
    host.unload_world();
    assert_eq!(host.env.fx_rng_state, INITIAL_FX_RNG_STATE);
}

#[test]
fn on_knock_over_node_uses_sign_obj_e_prefix_and_handles_partial_vs_full_fall() {
    let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let c = openkor_scene::ClusterId(0);

    let make_sw = |g: &mut openkor_scene::SceneGraph, name: &str, active_slot: i32| {
        g.insert_node(openkor_scene::SceneNode {
            id: openkor_scene::NodeId(0),
            cluster: c,
            alive: true,
            name: name.to_owned(),
            raw_kind: 21,
            parent: None,
            flags: 0,
            sphere: openkor_scene::BoundingSphere::default(),
            slots: vec![Vec::new(), Vec::new()],
            kind: openkor_scene::SceneNodeKind::Switch {
                active_slot,
                refer_target: None,
                refer_node: None,
            },
        })
    };
    let make_group =
        |g: &mut openkor_scene::SceneGraph, name: &str, children: Vec<openkor_scene::NodeId>| {
            let gid = g.insert_node(openkor_scene::SceneNode {
                id: openkor_scene::NodeId(0),
                cluster: c,
                alive: true,
                name: name.to_owned(),
                raw_kind: 5,
                parent: None,
                flags: 0,
                sphere: openkor_scene::BoundingSphere::default(),
                slots: vec![children.clone()],
                kind: openkor_scene::SceneNodeKind::NamedGroup {
                    target_ref: String::new(),
                    target_node: None,
                },
            });
            for ch in children {
                g.node_mut(ch).unwrap().parent = Some(gid);
            }
            gid
        };

    // Bystander traffic light in the same room (must NEVER be touched!).
    let bystander_tl_sw = make_sw(&mut host.env.scene.graph, "TL_operative", 1);
    let bystander_tl_grp = make_group(
        &mut host.env.scene.graph,
        "PoleBystander",
        vec![bystander_tl_sw],
    );

    // Hit traffic light (`kind == 4`): `sign_obj` parent is `e_PoleTL`, `sign_frame` parent is room.
    let tl_sw = make_sw(&mut host.env.scene.graph, "TL_operative", 1);
    let tl_vis_grp = make_group(&mut host.env.scene.graph, "PoleTL", vec![tl_sw]);
    let tl_sign_obj = make_group(&mut host.env.scene.graph, "sharp_tl", vec![]);
    let tl_e_grp = make_group(&mut host.env.scene.graph, "e_PoleTL", vec![tl_sign_obj]);
    let tl_frame = make_group(&mut host.env.scene.graph, "frame_tl", vec![]);

    // Hit speed radar (`kind == 5`) and street lamp (`kind == 6`).
    let rad_sw = make_sw(&mut host.env.scene.graph, "RadarHeadOn", 0);
    let rad_vis_grp = make_group(&mut host.env.scene.graph, "PoleRad", vec![rad_sw]);
    let rad_sign_obj = make_group(&mut host.env.scene.graph, "sharp_rad", vec![]);
    let rad_e_grp = make_group(&mut host.env.scene.graph, "e_PoleRad", vec![rad_sign_obj]);
    let (rad_inst, _) = host.env.scene.graph.spawn_dynamic_instance(
        c,
        "anmobj0003001",
        Mat3x4::IDENTITY,
        None,
        openkor_scene::BoundingSphere::default(),
        None,
    );
    host.env.world_items.insert(
        3001,
        InteractiveWorldItem {
            kind: 3,
            resource_id: 3001,
            item_id: 3001,
            state: 0,
            lit_mask: 0,
            is_local: 1,
            trigger_time: 0.0,
            mod_name: "room_ap_001".to_owned(),
            item_name: "anmobj0003001".to_owned(),
            node: NativeSceneAdapter::encode_node(rad_inst),
        },
    );

    let lamp_sw = make_sw(&mut host.env.scene.graph, "FonarHeadOn", 0);
    let lamp_vis_grp = make_group(&mut host.env.scene.graph, "PoleLamp", vec![lamp_sw]);
    let lamp_sign_obj = make_group(&mut host.env.scene.graph, "sharp_lamp", vec![]);
    let lamp_e_grp = make_group(&mut host.env.scene.graph, "e_PoleLamp", vec![lamp_sign_obj]);
    let lamp_light = host.env.scene.graph.spawn_dynamic_light(
        c,
        "LampLight01",
        openkor_formats::b3d::B3dLightKind::Point,
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, -1.0),
        [1.0; 4],
        [0.0, 20.0, 0.0],
        true,
    );
    let lamp_glow = make_group(&mut host.env.scene.graph, "LampGlow01", vec![]);

    let room_id = make_group(
        &mut host.env.scene.graph,
        "room_ap_001",
        vec![
            bystander_tl_grp,
            tl_vis_grp,
            tl_e_grp,
            tl_frame,
            rad_vis_grp,
            rad_e_grp,
            lamp_vis_grp,
            lamp_e_grp,
            lamp_light,
            lamp_glow,
        ],
    );
    assert!(!room_id.0.eq(&u32::MAX));

    // 1. Traffic light partial bend (`over = false`): does NOT hide sign_obj or turn off TL_operative.
    host.env.on_knock_over_node(crate::host::SceneKnockOverCmd {
        node: NativeSceneAdapter::encode_node(tl_frame),
        sign_obj: NativeSceneAdapter::encode_node(tl_sign_obj),
        node_name: "frame_tl".to_owned(),
        world_mat: Mat3x4::IDENTITY,
        over: false,
        fell: false,
        kind: 4,
        extra_id: 0,
        extra_names: (String::new(), String::new()),
    });
    assert!(!host.env.scene.graph.is_node_hidden(tl_sign_obj));
    assert_eq!(host.env.scene.graph.selected_switch(tl_sw), 1);

    // 2. Traffic light full fall (`over = true`): hides sign_obj and flips ONLY `PoleTL/TL_operative -> 0`.
    host.env.on_knock_over_node(crate::host::SceneKnockOverCmd {
        node: NativeSceneAdapter::encode_node(tl_frame),
        sign_obj: NativeSceneAdapter::encode_node(tl_sign_obj),
        node_name: "frame_tl".to_owned(),
        world_mat: Mat3x4::IDENTITY,
        over: true,
        fell: true,
        kind: 4,
        extra_id: 0,
        extra_names: (String::new(), String::new()),
    });
    assert!(host.env.scene.graph.is_node_hidden(tl_sign_obj));
    assert_eq!(host.env.scene.graph.selected_switch(tl_sw), 0);
    assert_eq!(host.env.scene.graph.selected_switch(bystander_tl_sw), 1);

    // 3. Speed radar (`kind == 5`) and street lamp (`kind == 6`) disable on partial bend (`over = false`)!
    host.env.on_knock_over_node(crate::host::SceneKnockOverCmd {
        node: NativeSceneAdapter::encode_node(tl_frame),
        sign_obj: NativeSceneAdapter::encode_node(rad_sign_obj),
        node_name: "frame_rad".to_owned(),
        world_mat: Mat3x4::IDENTITY,
        over: false,
        fell: false,
        kind: 5,
        extra_id: 3001,
        extra_names: (String::new(), String::new()),
    });
    assert_eq!(host.env.world_items[&3001].state, -1);
    assert!(host.env.scene.graph.is_node_hidden(rad_inst));
    assert_eq!(host.env.scene.graph.selected_switch(rad_sw), 1);
    assert!(!host.env.scene.graph.is_node_hidden(rad_sign_obj));

    host.env.on_knock_over_node(crate::host::SceneKnockOverCmd {
        node: NativeSceneAdapter::encode_node(tl_frame),
        sign_obj: NativeSceneAdapter::encode_node(lamp_sign_obj),
        node_name: "frame_lamp".to_owned(),
        world_mat: Mat3x4::IDENTITY,
        over: false,
        fell: false,
        kind: 6,
        extra_id: 0,
        extra_names: ("LampLight01".to_owned(), "LampGlow01".to_owned()),
    });
    assert_eq!(host.env.scene.graph.selected_switch(lamp_sw), 1);
    assert!(host.env.scene.graph.is_node_hidden(lamp_glow));
    assert!(matches!(
        host.env.scene.graph.node(lamp_light).map(|n| &n.kind),
        Some(openkor_scene::SceneNodeKind::Light { i136: 0, .. })
    ));
}

#[test]
fn lightning_layer_triggers_every_10s_in_storm_and_clears_after_1s() {
    let mut flags = 1u32;
    let mut last_t = 0.0f64;

    // Before 10 s or while disabled (`thund=off` / `cloud_dark < 0.8`), bit 1 stays clear.
    NativeWorldHost::step_lightning_layer(&mut flags, &mut last_t, false, 9.5);
    assert_eq!(flags & 2, 0);
    NativeWorldHost::step_lightning_layer(&mut flags, &mut last_t, true, 12.0);
    assert_eq!(flags & 1, 1);
    assert_eq!(flags & 2, 0);

    // Once storm enables lightning after 10 s, bit 1 asserts and persists for 1.0 s.
    NativeWorldHost::step_lightning_layer(&mut flags, &mut last_t, false, 12.5);
    assert_eq!(flags & 2, 2);
    assert!((last_t - 12.5).abs() < 1e-9);
    NativeWorldHost::step_lightning_layer(&mut flags, &mut last_t, false, 13.4);
    assert_eq!(flags & 2, 2);
    NativeWorldHost::step_lightning_layer(&mut flags, &mut last_t, false, 13.6);
    assert_eq!(flags & 2, 0);

    // Next strike waits a full 10 s from `last_t = 12.5`.
    NativeWorldHost::step_lightning_layer(&mut flags, &mut last_t, false, 22.0);
    assert_eq!(flags & 2, 0);
    NativeWorldHost::step_lightning_layer(&mut flags, &mut last_t, false, 22.6);
    assert_eq!(flags & 2, 2);
}

#[test]
fn packet_a_triggers_roof_weather_zone_ring_race_and_trashbox_registration() {
    let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game");
    if !game_dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&game_dir));
    let mut host = NativeWorldHost::new(vfs);
    host.start_new_game("PacketACheck").unwrap();
    let _ = host.step_frame(16.666);
    let _ = host.step_frame(33.333);

    let pcar = host
        .world
        .core
        .player_view
        .validated_player_car(&host.world.core.vehicles)
        .expect("player car");
    let pid = host
        .world
        .core
        .vehicles
        .get(pcar)
        .and_then(|v| v.player)
        .expect("player id");
    let m = Mat3x4::translation(Vec3::new(25.0, 0.0, 0.0)).m;

    // 1. Trigger case 22 sets roof cover + weather flags (128 | 64); cases 4/5/6/28 match retail.
    host.env.roof_cover_active = false;
    host.world.core.weather.state.flags = 0;
    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 4,
            b: 0,
            has_data: false,
            data: [0.0; 4],
        },
    );
    assert!(host.env.roof_cover_active);
    assert_eq!(host.world.core.weather.state.flags & 128, 128);
    host.env.roof_cover_active = false;
    host.world.core.weather.state.flags = 0;
    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 5,
            b: 0,
            has_data: false,
            data: [0.0; 4],
        },
    );
    assert!(!host.env.roof_cover_active);
    assert_eq!(host.world.core.weather.state.flags & 128, 128);
    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 6,
            b: 1,
            has_data: false,
            data: [0.0; 4],
        },
    );
    assert_eq!(host.world.core.weather.state.fog_flag, 1);
    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 28,
            b: 0,
            has_data: false,
            data: [0.0; 4],
        },
    );
    assert!((host.env.coastal_surf_timer - 0.4).abs() < 1e-6);
    // `AiDriverHost::on_speed_fine` updates `last_fine_limit`/`last_fine_speed` for `show_event_banner`.
    AiDriverHost::on_speed_fine(&mut host.env, 60, 95);
    host.env.ui_events.pending_notices.clear();
    host.env.log.hud_messages.clear();
    TruckHost::show_event_banner(&mut host.env, 17, 500.0, "fine");
    assert!(matches!(
        host.env.ui_events.pending_notices.last(),
        Some(UiNoticeCardEvent::EventBanner {
            event_id: 17,
            fine_limit: 60,
            fine_speed: 95,
            ..
        })
    ));
    assert!(
        host.env.log.hud_messages.is_empty(),
        "show_event_banner must not echo card banners into the radio pager"
    );
    host.env.flush_deferred_ai(
        &mut host.world.core,
        &mut host.world.ai,
        vec![DeferredAiAction::ShowEventBanner {
            event_id: 14,
            value: 1000.0,
            message: "Line 1\nLine 2".to_owned(),
        }],
    );
    assert!(matches!(
        host.env.ui_events.pending_notices.last(),
        Some(UiNoticeCardEvent::EventBanner { event_id: 14, .. })
    ));
    assert!(
        host.env.log.hud_messages.is_empty(),
        "DeferredAiAction::ShowEventBanner must not echo multi-line banners into the radio pager"
    );

    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 22,
            b: 0,
            has_data: false,
            data: [0.0; 4],
        },
    );
    assert!(host.env.roof_cover_active);
    assert_eq!(host.world.core.weather.state.flags & (128 | 64), 128 | 64);

    // 2. Trigger case 23 blends weather zone smoothly across 50 m (`x = 25 -> d = 0.5`).
    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 23,
            b: 5, // 1-based WEATHER5 -> zone index 4
            has_data: true,
            data: [1.0, 0.0, 0.0, 0.0],
        },
    );
    assert_eq!(host.world.core.weather.mix.zones[0], 4);
    assert_eq!(host.world.core.weather.mix.zones[2], 4);
    assert!((host.world.core.weather.mix.v - 0.5).abs() < 1e-5);

    // 3. Ring-race case 7 wrong-way & sequential checkpoint progression + case 26 start gate.
    host.world.ai.globals.i6e0 = 1;
    host.world.ai.globals.b168 = 1;
    if let Some(p) = host.world.ai.players.get_mut(&pid) {
        p.flags |= 0x4000;
    }
    host.env.race_checkpoint = 0;
    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 7,
            b: 2,
            has_data: false,
            data: [0.0; 4],
        },
    );
    assert!(matches!(
        host.env.ui_events.pending_notices.last(),
        Some(UiNoticeCardEvent::RaceNotice { kind: 6, .. })
    ));
    host.env.ui_events.pending_notices.clear();
    for cp in 1..=4 {
        host.handle_player_world_event(
            pcar,
            &m,
            &WorldEventItem {
                a: 7,
                b: cp,
                has_data: false,
                data: [0.0; 4],
            },
        );
    }
    assert_eq!(host.env.race_lap, 1);
    assert_eq!(host.env.race_checkpoint, -1);
    assert!(matches!(
        host.env.ui_events.pending_notices.last(),
        Some(UiNoticeCardEvent::RaceNotice {
            kind: 3,
            lap: 1,
            total_laps: 3
        })
    ));
    host.handle_player_world_event(
        pcar,
        &m,
        &WorldEventItem {
            a: 26,
            b: 0,
            has_data: false,
            data: [0.0; 4],
        },
    );
    assert_eq!(host.world.core.player_view.start_lights.phase_72, 0);

    // 4. `PR_HEADLIGHT_PROTECTION` syncs `half_damage_21556` & `ramps_21152[7]`, and STO/Arcade
    //    unconditionally reset `cab.wear.ramps[2..3]`.
    let mut upgrades = [0i32; 19];
    upgrades[17] = 1;
    host.world.core.vehicles.apply_upgrade_switches(
        pcar,
        &upgrades,
        &mut host.world.core.cabs,
        &mut host.env,
    );
    let v = host.world.core.vehicles.get(pcar).unwrap();
    assert_eq!(v.ramps_21152[7].range, 1);
    assert_eq!(v.half_damage_21556, 1);

    let cab_id = v.cab.expect("player cab");
    host.world.core.cabs.ramp_set_position(cab_id, 2, 0.25);
    host.world.core.cabs.ramp_set_position(cab_id, 3, 0.30);
    if let Some(cab) = host.world.core.cabs.get_mut(cab_id) {
        cab.wear.wear_ramps[0].level = 2;
        cab.wear.wear_ramps[0].frac = 0.5;
    }
    let repaired = host.ui_arcade_auto_repair();
    assert!(repaired.is_some(), "expected arcade auto-repair to run");
    let cab = host.world.core.cabs.get(cab_id).unwrap();
    assert!((cab.wear.ramps[2].position() - 1.0).abs() < 1e-5);
    assert!((cab.wear.ramps[3].position() - 1.0).abs() < 1e-5);

    // 4b. Arcade auto-repair with $0 does not spam `$0` repairs or reset ramps for free,
    //     and partial cash with `used_flag` charges only for actual repair without overcharging.
    let pid = crate::scenario_runner::ScenarioRunner::player_id(&host).expect("player id");
    host.world.with_ai(&mut host.env, |ai, ah| {
        ai.player_set_money(pid, 0.0, ah);
    });
    host.world.core.cabs.ramp_set_position(cab_id, 2, 0.40);
    if let Some(cab) = host.world.core.cabs.get_mut(cab_id) {
        cab.wear.wear_ramps[0].level = 2;
        cab.wear.wear_ramps[0].frac = 0.5;
    }
    assert!(
        host.ui_arcade_auto_repair().is_none(),
        "broke player must not trigger $0 arcade repair spam"
    );
    assert!(
        (host.world.core.cabs.get(cab_id).unwrap().wear.ramps[2].position() - 0.40).abs() < 1e-5,
        "broke player must not get free ramp reset"
    );
    // Partial cash with `used_flag` (`0x0200_0000`) pays only `repair_cost`, not full cash.
    let dmg_before = host.world.core.vehicles.car_health_555500(
        pcar,
        &host.world.core.fleet,
        &host.world.core.cabs,
    );
    let expected_repair = (dmg_before * 5000.0) as i32;
    if let Some(pl) = host.world.ai.players.get_mut(&pid) {
        pl.flags |= 0x0200_0000;
    }
    host.world.with_ai(&mut host.env, |ai, ah| {
        ai.player_set_money(pid, f64::from(expected_repair) + 200.0, ah);
    });
    if let Some((paid, cleared_used)) = host.ui_arcade_auto_repair()
        && !cleared_used
    {
        assert!(
            paid <= expected_repair,
            "partial arcade repair with used_flag must not overcharge ({paid} > {expected_repair})"
        );
    }

    // 4c. STO button 5 (`Car_StepAllLevels`) with `amount = 2.0` repairs BOTH tractor and
    //     hitched trailer even when combined body damage exceeds 1.0.
    let _ = host.ui_attach_semi_trailer(0, 0);
    if let Some(tid) = host
        .world
        .core
        .vehicles
        .get(pcar)
        .and_then(|v| v.hitch_partner)
    {
        let p_body = host.world.core.vehicles.get(pcar).unwrap().body;
        let t_body = host.world.core.vehicles.get(tid).unwrap().body;
        if let Some(b) = host.world.core.fleet.get_mut(p_body) {
            for s in b.damage_slots.iter_mut().take(9) {
                s.progress.max_step = s.progress.max_step.max(4);
                s.progress.set_step(s.progress.max_step);
            }
        }
        if let Some(b) = host.world.core.fleet.get_mut(t_body) {
            for s in b.damage_slots.iter_mut().take(9) {
                s.progress.max_step = s.progress.max_step.max(4);
                s.progress.set_step(s.progress.max_step);
            }
        }
        let mut amt = 2.0f32;
        host.world.service_repair(pcar, 5, &mut amt);
        let p_rem: f32 = host.world.core.fleet.get(p_body).unwrap().damage_slots[..9]
            .iter()
            .map(|s| s.progress.part)
            .sum();
        let t_rem: f32 = host.world.core.fleet.get(t_body).unwrap().damage_slots[..9]
            .iter()
            .map(|s| s.progress.part)
            .sum();
        assert!(
            p_rem < 0.05 && t_rem < 0.05,
            "button 5 with amount=2.0 must repair both tractor ({p_rem}) and trailer ({t_rem})"
        );
    }

    // 5. Physical `anmobj0201..0209` (`kind == 2`, rows `201..=209`) are registered on retail `ac`
    //    and their `TrashBox` movers stay sleeping (`state_1200 == 0`) in `step_free_movers`.
    let vfs_arc = Arc::clone(&host.env.vfs);
    let plan = host
        .env
        .scene
        .load_room(&*vfs_arc, "ac", "room_ac_000")
        .expect("load_room ac");
    host.env
        .apply_stream_plan(&mut host.world.core, &mut host.world.ai, &plan);
    let trash_count = host
        .world
        .core
        .fleet
        .iter_active()
        .filter_map(|mid| host.world.core.fleet.get(mid))
        .filter(|m| m.kind == MoverKind::TrashBox && m.item.state_1200 == 0)
        .count();
    assert!(
        trash_count > 0,
        "expected sleeping physical TrashBox movers from retail ac anmobj0201..0209"
    );
}

#[test]
fn truck_ini_effects_wdemo_parses_and_survives_bind_world_presenter() {
    let on_doc = openkor_formats::ini::IniDocument::parse(b"[EFFECTS]\r\nwdemo = ON ; demo\r\n");
    let off_doc = openkor_formats::ini::IniDocument::parse(b"[EFFECTS]\r\nwdemo = off\r\n");
    let absent_doc = openkor_formats::ini::IniDocument::parse(b"[EFFECTS]\r\ntrafs = 50\r\n");
    assert!(parse_effects_wdemo(&on_doc));
    assert!(!parse_effects_wdemo(&off_doc));
    assert!(!parse_effects_wdemo(&absent_doc));

    // Regression (review #1): `WeatherRuntime::bind_world_presenter` on new-game / save-load
    // must preserve `demo_mode` parsed from `TRUCK.INI`.
    let mut host = NativeWorldHost::new(Arc::new(openkor_vfs::MemoryVfs::new()));
    host.world.core.weather.state.demo_mode = parse_effects_wdemo(&on_doc);
    host.world.core.weather.bind_world_presenter();
    assert!(
        host.world.core.weather.state.demo_mode,
        "bind_world_presenter must preserve TRUCK.INI wdemo=on"
    );
}

#[test]
fn deactivate_module_resources_skips_protected_ids_for_neighbor_teleport() {
    let mut host = NativeWorldHost::new(Arc::new(openkor_vfs::MemoryVfs::new()));
    let _ = host.env.resources.ensure_row(100);
    host.env.resources.ensure_module("aq");
    host.env
        .resources
        .set_module_state("aq", ModuleResState::ActiveInScene);

    let player_rid = 100_001;
    let trailer_rid = 100_002;
    let other_rid = 100_003;
    for rid in [player_rid, trailer_rid, other_rid] {
        let _ = host.env.resources.create_entry(rid, "aq");
        let _ = host.env.resources.set_data(rid, "aq", vec![0u8; 16]);
        let _ = host.env.resources.begin_charge_entry(rid);
        if rid == player_rid
            && let Some(entry) = host.env.resources.get_mut(rid)
        {
            entry.flags = 1;
        }
    }

    host.env.deactivate_module_resources(
        &mut host.world.core,
        &mut host.world.ai,
        "aq",
        &[player_rid, trailer_rid],
    );

    assert_eq!(
        host.env.resources.module_state("aq"),
        Some(ModuleResState::Parked)
    );
    assert_eq!(
        host.env.resources.get(player_rid).map(|e| e.status),
        Some(crate::resource_table::ResourceStatus::Active),
        "player vehicle must stay Active when teleporting into already-mounted neighbor"
    );
    assert_eq!(
        host.env.resources.get(trailer_rid).map(|e| e.status),
        Some(crate::resource_table::ResourceStatus::Active),
        "attached trailer must stay Active when teleporting into already-mounted neighbor"
    );
    assert_eq!(
        host.env.resources.get(other_rid).map(|e| e.status),
        Some(crate::resource_table::ResourceStatus::Parked),
        "non-protected module resources must still deactivate cleanly"
    );
}

#[test]
fn ui_movie_queue_is_bounded_cleared_on_reset_and_gates_race_win_to_sp() {
    let mut events = UiWorldEvents::default();
    for _ in 0..12 {
        events.push_movie(UiMovieKind::Arrest);
    }
    assert_eq!(events.pending_movies.len(), 8);
    events.push_movie(UiMovieKind::MafiaCargo);
    assert_eq!(events.pending_movies.len(), 8);
    assert_eq!(events.pending_movies.back(), Some(&UiMovieKind::MafiaCargo));

    let vfs = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);
    let pid = PlayerId::from_raw(1).unwrap();
    let mut p = openkor_ai::world::types::Player::new(pid, "Driver");
    p.kind = 1;
    host.world.ai.players.insert(pid, p);
    let win_info = FinishEventInfo {
        flags: 1,
        count: 1,
        level: 2,
        delay: 0.0,
        sum: 5000.0,
        price: 0.0,
        value: 0.0,
        integrity: 1.0,
        elapsed_time: 10.0,
    };
    host.env.input.net_game_mode = 0;
    host.env
        .record_player_finish_event(&mut host.world.ai, pid, Some(&win_info));
    assert_eq!(
        host.env.ui_events.pending_movies.pop_front(),
        Some(UiMovieKind::RaceWin)
    );
    assert!(host.world.ai.player_licence_movie_shown(pid));
    assert_eq!(host.env.ui_events.pending_notices.len(), 1);

    // Deviation DEV-025: a second singleplayer win suppresses repeat `trw.bne` while
    // still delivering the HUD notice card.
    host.env
        .record_player_finish_event(&mut host.world.ai, pid, Some(&win_info));
    assert!(host.env.ui_events.pending_movies.is_empty());
    assert_eq!(host.env.ui_events.pending_notices.len(), 2);

    // Multiplayer mode must not queue the singleplayer race-win clip even before it was shown.
    host.world
        .ai
        .players
        .get_mut(&pid)
        .unwrap()
        .licence_movie_shown = false;
    host.env.input.net_game_mode = 1;
    host.env
        .record_player_finish_event(&mut host.world.ai, pid, Some(&win_info));
    assert!(host.env.ui_events.pending_movies.is_empty());
    assert!(!host.world.ai.player_licence_movie_shown(pid));

    // World unload clears pending movies.
    host.env.ui_events.push_movie(UiMovieKind::MafiaMoney);
    host.unload_world();
    assert!(host.env.ui_events.pending_movies.is_empty());
}

#[test]
fn on_radio_command_queues_arrest_mafia_cargo_and_mafia_money_movies() {
    use crate::host::TruckHost;
    use crate::ids::MoverId;
    use crate::vehicle::{CabDispatchKind, SpawnVehicleParams, VehicleKind};
    use openkor_ai::world::types::{DriverVehicle, Merchandise, Player, PlayerOrder};

    let mut host = NativeWorldHost::new(Arc::new(MemoryVfs::new()));
    let pid = PlayerId::from_raw(1).unwrap();
    let car = host.world.core.vehicles.spawn_vehicle(SpawnVehicleParams {
        kind: VehicleKind::Standard,
        cab_dispatch: CabDispatchKind::PhysicsOnly,
        body: MoverId::new(1, 1).unwrap(),
        cab: None,
        car_type: 0,
        resource_id: 1,
    });
    host.world.core.vehicles.get_mut(car).unwrap().player = Some(pid);
    host.world.core.player_view.player_car = Some(car);

    host.world.ai.merchandise.push(Merchandise {
        max_price: 10_000.0,
        ..Merchandise::default()
    });

    let mut p = Player::new(pid, "Driver");
    p.kind = 1;
    p.money = 50_000.0;
    p.law.cglt1.d0 = 2_000.0;
    let mut pv = DriverVehicle {
        vehicle_descr_idx: 0,
        ..DriverVehicle::default()
    };
    pv.orders.push(PlayerOrder {
        cargo_id: 0,
        dest_town: 0,
        src_town: 0,
        pos: openkor_road::PositionId::default(),
        quantity: 10.0, // sqrt(10000*10) * (1 - 0) * 10 = 3162 > debt 2000 -> MafiaCargo
        price: 10_000.0,
        remaining_fraction: 0.0,
        deadline: 100.0,
        created: 0.0,
        route_duration: 10.0,
        order_kind: 0,
        route_cost: 0.0,
        player_refs: Vec::new(),
        ref_count: 0,
        slot_a: 0,
        slot_b: 0,
        seen_flag: -1,
    });
    p.primary_vehicle = Some(pv);
    host.world.ai.players.insert(pid, p);

    // cmd == 2 -> Arrest (`trp.bne`)
    TruckHost::on_radio_command(&mut host.env, &mut host.world.core, &mut host.world.ai, 2);
    assert_eq!(
        host.env.ui_events.pending_movies.pop_front(),
        Some(UiMovieKind::Arrest)
    );

    // cmd == 3 with cargo value (5000) > debt (2000) -> MafiaCargo (`trml.bne`)
    TruckHost::on_radio_command(&mut host.env, &mut host.world.core, &mut host.world.ai, 3);
    assert_eq!(
        host.env.ui_events.pending_movies.pop_front(),
        Some(UiMovieKind::MafiaCargo)
    );

    // cmd == 3 with no cargo (value 0 <= debt 2000) -> MafiaMoney (`trmm.bne`)
    host.world.ai.players.get_mut(&pid).unwrap().law.cglt1.d0 = 2_000.0;
    TruckHost::on_radio_command(&mut host.env, &mut host.world.core, &mut host.world.ai, 3);
    assert_eq!(
        host.env.ui_events.pending_movies.pop_front(),
        Some(UiMovieKind::MafiaMoney)
    );
}

#[test]
fn ai_event_12_queues_bankrupt_player_win_and_ai_win_and_null_finish_is_noop() {
    use openkor_ai::world::types::Player;

    let mut host = NativeWorldHost::new(Arc::new(MemoryVfs::new()));
    let human = PlayerId::from_raw(1).unwrap();
    let rival = PlayerId::from_raw(2).unwrap();

    let mut p_human = Player::new(human, "Human");
    p_human.kind = 1;
    p_human.b792 = true;
    p_human.money = 1000.0;
    host.world.ai.players.insert(human, p_human);

    let mut p_rival = Player::new(rival, "Rival");
    p_rival.kind = 2;
    p_rival.b792 = true;
    host.world.ai.players.insert(rival, p_rival);

    // Event 11 with `None` is a retail no-op and must never queue EndGame.
    host.env
        .record_player_finish_event(&mut host.world.ai, rival, None);
    assert_eq!(host.env.ui_events.pending_end_game, None);

    // Negative balance schedules a one-shot Bankrupt check at `t + 8.0`.
    host.world.ai.globals.last_event_time = 100.0;
    host.world.ai.scheduler.active = true;
    host.world.with_ai(&mut host.env, |ai, ah| {
        ai.player_set_money(human, -500.0, ah);
    });

    // Before 8 s have elapsed, bankruptcy has not fired.
    host.world.ai.globals.last_event_time = 107.9;
    host.world.with_ai(&mut host.env, |ai, ah| {
        assert_eq!(ai.run_next_due_task(ah), None);
    });
    assert_eq!(host.env.ui_events.pending_end_game, None);

    // Once 8 s elapse with negative balance, TaskKind::Bankrupt sets 0x10000 and fires event 12.
    host.world.ai.globals.last_event_time = 108.1;
    host.world.ai.scheduler.active = true;
    host.world.with_ai(&mut host.env, |ai, ah| {
        assert_eq!(
            ai.run_next_due_task(ah),
            Some(openkor_ai::world::tasks::TaskKind::Bankrupt { player: human })
        );
    });
    assert_ne!(host.world.ai.players[&human].flags & 0x10000, 0);
    assert_eq!(
        host.env.ui_events.pending_end_game.take(),
        Some(UiEndGameKind::Bankrupt)
    );

    // Recovering balance to >= 0 before the 8 s grace period clears 0x10000 and does not fire.
    host.world.ai.globals.last_event_time = 200.0;
    host.world.with_ai(&mut host.env, |ai, ah| {
        ai.player_set_money(human, -10.0, ah);
        ai.player_set_money(human, 50.0, ah);
    });
    host.world.ai.globals.last_event_time = 208.1;
    host.world.ai.scheduler.active = true;
    host.world.with_ai(&mut host.env, |ai, ah| {
        let _ = ai.run_next_due_task(ah);
    });
    assert_eq!(host.world.ai.players[&human].flags & 0x10000, 0);
    assert_eq!(host.env.ui_events.pending_end_game, None);

    // Event 12 without 0x10000 queues PlayerWin for local human and AiWin for a rival.
    let rc_win = host
        .world
        .with_ai(&mut host.env, |ai, ah| ai.ai_player_event(human, 12, 0, ah));
    assert_eq!(rc_win, -1);
    assert_eq!(
        host.env.ui_events.pending_end_game.take(),
        Some(UiEndGameKind::PlayerWin)
    );

    let rc_ai = host
        .world
        .with_ai(&mut host.env, |ai, ah| ai.ai_player_event(rival, 12, 0, ah));
    assert_eq!(rc_ai, -1);
    assert_eq!(
        host.env.ui_events.pending_end_game.take(),
        Some(UiEndGameKind::AiWin)
    );
}

#[test]
fn bullet_fly_emits_ground_hit_visual_event_on_static_geometry() {
    use openkor_formats::b3d::B3dInts3;
    use openkor_math::Plane;
    use openkor_scene::{
        BoundingSphere, ClusterId, NodeId, SceneNode, SceneNodeKind, ScenePolygon, SceneShape,
    };

    let mut host = NativeWorldHost::new(Arc::new(MemoryVfs::new()));
    let common = ClusterId(0);
    let room_id = host.env.scene.graph.insert_node(SceneNode {
        id: NodeId(0),
        cluster: common,
        alive: true,
        name: "room_test".to_owned(),
        raw_kind: 19,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });
    let ground_id = host.env.scene.graph.insert_node(SceneNode {
        id: NodeId(0),
        cluster: common,
        alive: true,
        name: "ground_hit".to_owned(),
        raw_kind: 23,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Trigger {
            info: B3dInts3 {
                a: 1,
                b: 4,
                values: vec![],
            },
            shape: SceneShape::Polygons(vec![ScenePolygon {
                plane: Plane {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 0.0,
                },
                center: Vec3::ZERO,
                radius: 15.0,
                points: vec![
                    Vec3::new(-10.0, -10.0, 0.0),
                    Vec3::new(10.0, -10.0, 0.0),
                    Vec3::new(10.0, 10.0, 0.0),
                    Vec3::new(-10.0, 10.0, 0.0),
                ],
            }]),
        },
    });
    let road_group_id = host.env.scene.graph.insert_node(SceneNode {
        id: NodeId(0),
        cluster: common,
        alive: true,
        name: "road_test".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::NamedGroup {
            target_ref: "ground_hit".to_owned(),
            target_node: Some(ground_id),
        },
    });
    host.env.scene.graph.attach_child(room_id, 0, road_group_id);
    let room_h = NativeSceneAdapter::encode_node(room_id);

    // Downward bullet missing any vehicle hits static asphalt/ground and carries `hit_point`.
    host.env.handle_bullet_fly(
        &mut host.world.core,
        &mut host.world.ai,
        room_h,
        Vec3::new(1.0, 2.0, 20.0),
        Vec3::new(1.0, 2.0, -5.0),
        None,
        2.0,
    );
    // Ray shooting past the ground quad misses completely (`hit_point == None`).
    host.env.handle_bullet_fly(
        &mut host.world.core,
        &mut host.world.ai,
        room_h,
        Vec3::new(50.0, 50.0, 20.0),
        Vec3::new(50.0, 50.0, -5.0),
        None,
        2.0,
    );

    assert_eq!(host.env.ui_events.pending_bullets.len(), 2);
    let hit_ev = host.env.ui_events.pending_bullets[0];
    assert!(!hit_ev.hit_car);
    let pt = hit_ev
        .hit_point
        .expect("static ground hit must carry hit_point for bulletDust");
    assert!((pt.x - 1.0).abs() < 1e-4 && (pt.y - 2.0).abs() < 1e-4 && pt.z.abs() < 1e-4);

    let miss_ev = host.env.ui_events.pending_bullets[1];
    assert!(!miss_ev.hit_car);
    assert!(miss_ev.hit_point.is_none());
}

#[test]
fn query_light_set_events_resolves_fire_zone_station_matrix_cached_and_uncached() {
    use crate::player_view::{CarSceneEvent, VehicleHost};
    use openkor_formats::b3d::B3dInts3;
    use openkor_scene::{BoundingSphere, ClusterId, NodeId, SceneNode, SceneNodeKind, SceneShape};

    let mut host = NativeWorldHost::new(Arc::new(MemoryVfs::new()));
    let clu = ClusterId(0);
    let room_id = host.env.scene.graph.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "room_gas".to_owned(),
        raw_kind: 19,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 200.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });
    let proto_id = host.env.scene.graph.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "AnmObj0004".to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    });
    let mat_a = Mat3x4::translation(Vec3::new(120.0, -40.0, 5.0));
    let mat_b = Mat3x4::rotation_z(core::f32::consts::FRAC_PI_2)
        .mul_mat(&Mat3x4::translation(Vec3::new(-80.0, 210.0, 3.0)));
    let (inst_a, _) = host.env.scene.graph.spawn_dynamic_instance(
        clu,
        "anmobj0004_a",
        mat_a,
        Some(proto_id),
        BoundingSphere::new(Vec3::ZERO, 20.0),
        None,
    );
    let (inst_b, _) = host.env.scene.graph.spawn_dynamic_instance(
        clu,
        "anmobj0004_b",
        mat_b,
        Some(proto_id),
        BoundingSphere::new(Vec3::ZERO, 20.0),
        None,
    );
    let mk_trig = |g: &mut openkor_scene::SceneGraph, name: &str, res_id: i32| {
        g.insert_node(SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: name.to_owned(),
            raw_kind: 30,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 200.0),
            slots: Vec::new(),
            kind: SceneNodeKind::Trigger {
                shape: SceneShape::SphereInside {
                    center: Vec3::ZERO,
                    radius: 200.0,
                },
                info: B3dInts3 {
                    a: 32,
                    b: res_id,
                    values: Vec::new(),
                },
            },
        })
    };
    let trig_a = mk_trig(&mut host.env.scene.graph, "benzo_a", 5001);
    let trig_b = mk_trig(&mut host.env.scene.graph, "benzo_b", 5002);
    host.env.scene.graph.node_mut(room_id).unwrap().slots[0]
        .extend([inst_a, inst_b, trig_a, trig_b]);

    // Station A has cached `node`; station B has `node: NULL` (loaded save / late mount).
    host.env.world_items.insert(
        5001,
        InteractiveWorldItem {
            kind: 4,
            resource_id: 5001,
            item_id: 5001,
            state: 0,
            lit_mask: 0b00_01_00,
            is_local: 1,
            trigger_time: 0.0,
            mod_name: "room_gas".to_owned(),
            item_name: "anmobj0004_a".to_owned(),
            node: NativeSceneAdapter::encode_node(inst_a),
        },
    );
    host.env.world_items.insert(
        5002,
        InteractiveWorldItem {
            kind: 4,
            resource_id: 5002,
            item_id: 5002,
            state: 0,
            lit_mask: 0b01_00_00,
            is_local: 1,
            trigger_time: 0.0,
            mod_name: "room_gas".to_owned(),
            item_name: "anmobj0004_b".to_owned(),
            node: HostNodeHandle::NULL,
        },
    );

    let room_h = NativeSceneAdapter::encode_node(room_id);
    let events = host.env.query_light_set_events(room_h, Vec3::ZERO);
    assert_eq!(events.len(), 2);
    assert_eq!(
        events[0],
        CarSceneEvent::FireZone {
            mask: 0b00_01_00,
            station_mat: mat_a,
        }
    );
    assert_eq!(
        events[1],
        CarSceneEvent::FireZone {
            mask: 0b01_00_00,
            station_mat: mat_b,
        }
    );
}

#[test]
fn boot_catalog_prefers_overlay_tch_merges_partial_and_fails_closed() {
    use openkor_vfs::{HostFs, MemoryVfs, OverlayVfs};

    let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
    if !game_dir.join("vehicle.tech").is_file() {
        return;
    }
    let base: Arc<dyn Vfs> = Arc::new(HostFs::with_root(&game_dir));

    // 1. Stock retail without truck2.tch falls back to vehicle.tech identically.
    let stock = load_catalog_for_boot(base.as_ref(), "truck2.tch").expect("stock load");
    assert_eq!(stock.types.active_count(), 43);
    assert_eq!(stock.models.active_count(), 29);

    // 2. Overlay supplying vehicle-only `.tch` overrides vehicles & preserves stock scenery.
    let mod_veh = MemoryVfs::new();
    mod_veh
        .write(
            "truck2.tch",
            b"[WHAT]\nwhat=tech\n[CARS]\n1veh=ModSedan\n\
              [ModSedan]\nprefix=ModSedan\nCenterMassInB3D=0 0 0.5\n",
        )
        .expect("write veh tch");
    let overlay_veh = OverlayVfs::new(vec![Arc::new(mod_veh)], Arc::clone(&base));
    let merged_veh =
        load_catalog_for_boot(&overlay_veh, "truck2.tch").expect("vehicle-only overlay");
    assert_eq!(merged_veh.types.active_count(), 1);
    assert_eq!(merged_veh.types.records[0].type_name, "ModSedan");
    assert_eq!(merged_veh.models.active_count(), 29);
    assert_eq!(merged_veh.models.find_by_name("Tree_Fir"), Some(28));

    // 3. Overlay supplying scenery-only `.tch` overrides scenery & preserves stock vehicles.
    let mod_sc = MemoryVfs::new();
    mod_sc
        .write(
            "truck2.tch",
            b"[TECH01]\nnode=ModCrate\nmass=200\n\
              Corner_Mark_1=-1 -1 0\nCorner_Mark_2=1 1 2\n",
        )
        .expect("write scenery tch");
    let overlay_sc = OverlayVfs::new(vec![Arc::new(mod_sc)], Arc::clone(&base));
    let merged_sc = load_catalog_for_boot(&overlay_sc, "truck2.tch").expect("scenery-only overlay");
    assert_eq!(merged_sc.types.active_count(), 43);
    assert_eq!(merged_sc.models.active_count(), 1);
    assert_eq!(merged_sc.models.records[0].name, "ModCrate");

    // 4. Malformed or empty `.tch` fails closed (does NOT fall back to vehicle.tech).
    let mod_bad = MemoryVfs::new();
    mod_bad
        .write("truck2.tch", b"[WHAT]\nwhat=tech\n")
        .expect("write empty tch");
    let overlay_bad = OverlayVfs::new(vec![Arc::new(mod_bad)], Arc::clone(&base));
    assert!(matches!(
        load_catalog_for_boot(&overlay_bad, "truck2.tch"),
        Err(NativeHostError::Fatal(_))
    ));

    // 5. Vehicle-only `.tch` with NO `vehicle.tech` in VFS succeeds with 0 models.
    let standalone = MemoryVfs::new();
    standalone
        .write(
            "truck2.tch",
            b"[CARS]\n1veh=Solo\n[Solo]\nprefix=Solo\nCenterMassInB3D=0 0 0.5\n",
        )
        .expect("write standalone tch");
    let solo = load_catalog_for_boot(&standalone, "truck2.tch").expect("standalone tch");
    assert_eq!(solo.types.active_count(), 1);
    assert_eq!(solo.models.active_count(), 0);

    // 6. Empty `tch_file` or directory `tch_file` falls back cleanly to stock `vehicle.tech`.
    let dir_mod = MemoryVfs::new();
    dir_mod.create_dir_all("truck2.tch").expect("create dir");
    let overlay_dir = OverlayVfs::new(vec![Arc::new(dir_mod)], Arc::clone(&base));
    assert_eq!(
        load_catalog_for_boot(&overlay_dir, "truck2.tch")
            .expect("dir fallback")
            .types
            .active_count(),
        43
    );
    assert_eq!(
        load_catalog_for_boot(base.as_ref(), "")
            .expect("empty tch_file fallback")
            .types
            .active_count(),
        43
    );
}

#[test]
fn native_host_handles_over_80_car_types_and_over_35_scenery_models() {
    use openkor_vfs::MemoryVfs;

    let mut text = String::from("[WHAT]\nwhat=tech\n[CARS]\n");
    for i in 1..=85 {
        text.push_str(&format!("{i}veh=Car{i}\n"));
    }
    for i in 1..=85 {
        text.push_str(&format!(
            "[Car{i}]\nprefix=Car{i}\nCenterMassInB3D=0 0 0.5\n"
        ));
    }
    for num in (1..=30).chain(61..=70) {
        text.push_str(&format!(
            "[TECH{num:02}]\nnode=Box{num:02}\nmass=150\n\
             Corner_Mark_1=-1 -1 0\nCorner_Mark_2=1 1 2\n"
        ));
    }

    let vfs = MemoryVfs::new();
    vfs.write("truck2.tch", text.as_bytes()).expect("write tch");
    let vfs_arc: Arc<dyn Vfs> = Arc::new(vfs);
    let mut host = NativeWorldHost::new(Arc::clone(&vfs_arc));

    host.world.core.catalog =
        load_catalog_for_boot(vfs_arc.as_ref(), "truck2.tch").expect("load expanded catalog");
    let tc = host.world.core.catalog.types.active_count();
    let mc = host.world.core.catalog.models.active_count();
    assert_eq!(tc, 85);
    assert_eq!(mc, 40);

    // Add scene nodes for extended indices 84 (car) and 39 (scenery, Box70)
    let clu = host.env.scene.graph.add_empty_cluster("trucks");
    let mk_group = |name: &str| openkor_scene::SceneNode {
        id: openkor_scene::NodeId(0),
        cluster: clu,
        alive: true,
        name: name.to_owned(),
        raw_kind: 5,
        parent: None,
        flags: 0,
        sphere: openkor_scene::BoundingSphere::new(Vec3::ZERO, 2.0),
        slots: vec![Vec::new()],
        kind: openkor_scene::SceneNodeKind::NamedGroup {
            target_ref: String::new(),
            target_node: None,
        },
    };
    let car85_node = host.env.scene.graph.insert_node(mk_group("Car85"));
    let box70_node = host.env.scene.graph.insert_node(mk_group("Box70"));

    host.load_car_models_from_scene();
    host.load_scenery_collision_from_scene();
    host.init_world_rows_and_budget();

    assert_eq!(host.env.car_body_nodes.len(), 85);
    assert_eq!(host.env.car_body_nodes[84], Some(car85_node));
    assert_eq!(host.world.core.vehicles.car_models.len(), 85);
    assert_eq!(host.env.scenery_model_nodes.len(), 40);
    assert_eq!(host.env.scenery_model_nodes[39], Some(box70_node));
    assert!(host.env.resources.has_row(270)); // row 200 + TECH70
}

#[test]
fn world_load_session_stepped_new_game_and_load_save_match_sync_oracle_bit_exact() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game");
    if !dir.join("ENV").join("ap.b3d").is_file() {
        return;
    }
    let fixture = dir.join("DRIVER.pl1");
    let base_vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&dir));

    // 1. Default `start_new_game` (preserves TRUCK.INI defaults): sync vs stepped.
    let mut sync_host = NativeWorldHost::new(Arc::clone(&base_vfs));
    sync_host.boot_assets().unwrap();
    sync_host.start_new_game("DRIVER").unwrap();
    sync_host.step_frame(1.0 / 60.0);
    let sync_snap = sync_host.oracle_frame_snapshot(1, false);

    let mut step_host = NativeWorldHost::new(Arc::clone(&base_vfs));
    step_host.boot_assets().unwrap();
    let mut session = WorldLoadSession::new(WorldLoadRequest::NewGame {
        driver_name: "DRIVER".to_owned(),
        retail_options: None,
    });
    let mut seen = Vec::new();
    while let WorldLoadStepOutcome::Continue {
        phase,
        phase_fraction,
    } = session.step(&mut step_host, 4).unwrap()
    {
        assert!(phase_fraction.is_finite() && (0.0..=1.0).contains(&phase_fraction));
        if seen.last() != Some(&phase) {
            seen.push(phase);
        }
    }
    assert!(seen.contains(&WorldLoadPhase::LoadingWorldData));
    assert!(seen.contains(&WorldLoadPhase::ComputingRoutes));
    assert!(seen.contains(&WorldLoadPhase::SpawningWorld));
    assert!(seen.contains(&WorldLoadPhase::LoadingTerrain));
    assert!(seen.contains(&WorldLoadPhase::LoadingStartArea));
    assert_eq!(step_host.env.traffic_scale, sync_host.env.traffic_scale);
    assert_eq!(step_host.env.day_len, sync_host.env.day_len);
    step_host.step_frame(1.0 / 60.0);
    let step_snap = step_host.oracle_frame_snapshot(1, false);
    assert_eq!(step_snap, sync_snap);

    // 2. Fail-closed `.pl1` error must NOT unload active world state.
    let active_car_before = step_host.world.core.player_view.player_car;
    assert!(step_host.env.world_loaded);
    assert!(active_car_before.is_some());
    let mut bad_save = WorldLoadSession::new(WorldLoadRequest::LoadSave {
        profile_path: "NONEXISTENT_PROFILE_999.pl1".to_owned(),
        save_name_cp1251: b"QSAVE".to_vec(),
    });
    assert_eq!(bad_save.current_phase(), WorldLoadPhase::ReadingSave);
    assert!(bad_save.step(&mut step_host, 4).is_err());
    assert!(step_host.env.world_loaded);
    assert_eq!(
        step_host.world.core.player_view.player_car,
        active_car_before
    );

    // 3. `start_new_game_with_options`: sync vs stepped.
    let opts = RetailStartOptions {
        arcade: true,
        start_car: true,
        traffic_pct: 70,
        day_pct: 40,
        weather_pct: 25,
    };
    sync_host
        .start_new_game_with_options(
            "OPTDRV",
            opts.arcade,
            opts.start_car,
            opts.traffic_pct,
            opts.day_pct,
            opts.weather_pct,
        )
        .unwrap();
    sync_host.step_frame(1.0 / 60.0);
    let sync_opt_snap = sync_host.oracle_frame_snapshot(2, false);

    let mut opt_session = WorldLoadSession::new(WorldLoadRequest::NewGame {
        driver_name: "OPTDRV".to_owned(),
        retail_options: Some(opts),
    });
    while let WorldLoadStepOutcome::Continue { .. } = opt_session.step(&mut step_host, 6).unwrap() {
    }
    step_host.step_frame(1.0 / 60.0);
    let step_opt_snap = step_host.oracle_frame_snapshot(2, false);
    assert_eq!(step_opt_snap, sync_opt_snap);

    // 4. `load_save` on retail `DRIVER.pl1` fixture: sync vs stepped.
    if let Ok(pl1_bytes) = std::fs::read(&fixture) {
        let mem = openkor_vfs::MemoryVfs::new();
        mem.write("FIXTURE_DRIVER.pl1", &pl1_bytes).unwrap();
        let overlay: Arc<dyn Vfs> = Arc::new(openkor_vfs::OverlayVfs::new(
            vec![Arc::new(mem) as Arc<dyn Vfs>],
            Arc::clone(&base_vfs),
        ));
        let prof =
            Pl1Profile::open(Arc::clone(&overlay), "FIXTURE_DRIVER.pl1", OpenMode::Read).unwrap();
        let saves = prof.list_saves().unwrap();
        if let Some(first_save) = saves.first() {
            let save_cp = first_save.cp1251.clone();
            let mut sync_s = NativeWorldHost::new(Arc::clone(&overlay));
            sync_s.boot_assets().unwrap();
            sync_s
                .load_save_cp1251("FIXTURE_DRIVER.pl1", &save_cp)
                .unwrap();
            sync_s.step_frame(1.0 / 60.0);
            let sync_save_snap = sync_s.oracle_frame_snapshot(1, false);

            let mut step_s = NativeWorldHost::new(Arc::clone(&overlay));
            step_s.boot_assets().unwrap();
            let mut save_session = WorldLoadSession::new(WorldLoadRequest::LoadSave {
                profile_path: "FIXTURE_DRIVER.pl1".to_owned(),
                save_name_cp1251: save_cp,
            });
            let mut save_phases = Vec::new();
            save_phases.push(save_session.current_phase());
            while let WorldLoadStepOutcome::Continue { phase, .. } =
                save_session.step(&mut step_s, 4).unwrap()
            {
                if save_phases.last() != Some(&phase) {
                    save_phases.push(phase);
                }
            }
            assert!(save_phases.contains(&WorldLoadPhase::ReadingSave));
            assert!(save_phases.contains(&WorldLoadPhase::PreparingWorld));
            assert!(save_phases.contains(&WorldLoadPhase::LoadingStartArea));
            step_s.step_frame(1.0 / 60.0);
            let step_save_snap = step_s.oracle_frame_snapshot(1, false);
            assert_eq!(step_save_snap, sync_save_snap);
        }
    }
}

#[test]
fn world_load_session_multiplayer_expected_phases_and_truckball_step() {
    let mk_cfg = |race_type: MultiplayerRaceType| MultiplayerStartConfig {
        is_host: true,
        race_type,
        arcade: true,
        traffic_pct: 50,
        day_pct: 50,
        weather_pct: 50,
        selected_vehicle: 0,
        selected_color: 0,
        driver_name: "MPDRV".to_owned(),
        local_player_index: 0,
        lobby_slot: 0,
        players_count: 2,
        lobby_nicknames: vec!["MPDRV".to_owned(), "PEER".to_owned()],
        local_transport_id: 1,
        remote_transport_ids: vec![2],
        peer_slots: std::collections::BTreeMap::from([(1, 0), (2, 1)]),
        send_rate_hz: 30,
    };

    let circuit_phases = WorldLoadSession::expected_phases(
        &WorldLoadRequest::Multiplayer(Box::new(mk_cfg(MultiplayerRaceType::Circuit))),
        "ENV/",
    );
    assert!(circuit_phases.contains(&WorldLoadPhase::LoadingRoads));
    assert!(circuit_phases.contains(&WorldLoadPhase::ComputingRoutes));

    let trial_phases = WorldLoadSession::expected_phases(
        &WorldLoadRequest::Multiplayer(Box::new(mk_cfg(MultiplayerRaceType::Trial))),
        "MTR/",
    );
    assert!(!trial_phases.contains(&WorldLoadPhase::LoadingRoads));
    assert!(trial_phases.contains(&WorldLoadPhase::SpawningWorld));

    let tb_phases = WorldLoadSession::expected_phases(
        &WorldLoadRequest::Multiplayer(Box::new(mk_cfg(MultiplayerRaceType::Truckball))),
        "ENV/",
    );
    assert_eq!(
        tb_phases,
        vec![
            WorldLoadPhase::PreparingWorld,
            WorldLoadPhase::LoadingTerrain,
            WorldLoadPhase::LoadingStartArea,
        ]
    );

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game");
    if !dir.join("MTB").join("tb.b3d").is_file() || !dir.join("MTR").join("terrain0.raw").is_file()
    {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&dir));
    let mut host = NativeWorldHost::new(vfs);
    host.boot_assets().unwrap();
    let mut session = WorldLoadSession::new(WorldLoadRequest::Multiplayer(Box::new(mk_cfg(
        MultiplayerRaceType::Truckball,
    ))));
    let mut observed = vec![session.current_phase()];
    while let WorldLoadStepOutcome::Continue { phase, .. } = session.step(&mut host, 4).unwrap() {
        observed.push(phase);
    }
    assert_eq!(observed, tb_phases);
    assert!(host.env.world_loaded);
    assert!(host.world.core.player_view.start_lights.hold_active_80);
    assert_ne!(host.world.core.weather.state.flags & 0x0001_0000, 0);

    // Stepped SP <-> MP road-subdir switch (`MTR/` Trial -> `ENV/` NewGame) exercises `LoadRoads`.
    if dir.join("MTR").join("tr.b3d").is_file() && dir.join("ENV").join("ap.b3d").is_file() {
        let mut trial_session = WorldLoadSession::new(WorldLoadRequest::Multiplayer(Box::new(
            mk_cfg(MultiplayerRaceType::Trial),
        )));
        let mut trial_seen = vec![trial_session.current_phase()];
        while let WorldLoadStepOutcome::Continue { phase, .. } =
            trial_session.step(&mut host, 8).unwrap()
        {
            if trial_seen.last() != Some(&phase) {
                trial_seen.push(phase);
            }
        }
        assert!(trial_seen.contains(&WorldLoadPhase::LoadingRoads));
        assert_eq!(host.env.ai_loaded_subdir(), "MTR/");

        let mut sp_session = WorldLoadSession::new(WorldLoadRequest::NewGame {
            driver_name: "BACK_TO_SP".to_owned(),
            retail_options: None,
        });
        let mut sp_seen = vec![sp_session.current_phase()];
        while let WorldLoadStepOutcome::Continue { phase, .. } =
            sp_session.step(&mut host, 8).unwrap()
        {
            if sp_seen.last() != Some(&phase) {
                sp_seen.push(phase);
            }
        }
        assert!(sp_seen.contains(&WorldLoadPhase::LoadingRoads));
        assert_eq!(host.env.ai_loaded_subdir(), "ENV/");
        assert!(host.env.world_loaded);
    }
}

#[test]
fn failed_road_subdir_switch_clears_ai_loaded_subdir_so_recovery_reloads() {
    let mem = openkor_vfs::MemoryVfs::new();
    let vfs: Arc<dyn Vfs> = Arc::new(mem);
    let mut host = NativeWorldHost::new(vfs);
    host.env.ai_loaded_subdir = "ENV/".to_owned();
    // Attempting to switch to a missing subdir fails AND must clear `ai_loaded_subdir`
    // rather than leaving stale `"ENV/"` over an empty `AiWorld`.
    assert!(host.ensure_ai_roads_subdir("MISSING_DIR/").is_err());
    assert!(
        host.env.ai_loaded_subdir().is_empty(),
        "ai_loaded_subdir must be cleared when road reload fails"
    );
}

#[test]
fn unload_world_and_ai_reset_clear_residual_state_and_bound_headless_logs() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
    if !dir.join("TRUCK.INI").is_file() {
        return;
    }
    let vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&dir));
    let mut host = NativeWorldHost::new(vfs);
    host.start_new_game("RESETCHECK").expect("start new game");

    // Dirty session state across game_state, pending_tree_swings, paused, ai_drivers, HostLog,
    // road secret flags (512), vehicle cost_ratio, and trashbox active_count.
    host.env.game_state.cab_flag = 1;
    host.env.game_state.cam_mode = 2;
    host.env.paused = true;
    host.world.core.ai_drivers.net_game_1316 = true;
    host.env
        .ui_events
        .pending_tree_swings
        .push_back(crate::native_host::TreeSwingVisualEvent {
            tree_node: openkor_scene::NodeId(1),
            impulse_xy: [1.0, 0.0],
            radius: 1.0,
        });
    for i in 0..5000 {
        host.env.log.push_hud_message(format!("msg-{i}"));
    }
    assert!(
        host.env.log.hud_messages.len() <= 4096,
        "HostLog must remain bounded"
    );
    if let Some(edge) = host.world.ai.road_net.edges.first_mut() {
        edge.flags |= 512;
    }
    if let Some(veh) = host.world.ai.vehicles.first_mut() {
        veh.active_count = 3;
        veh.cost_ratio = 0.25;
    }
    if let Some(tb) = host.world.ai.trashboxes.first_mut() {
        tb.active_count = 2;
    }

    host.unload_world();
    host.world.ai.reset();

    assert_eq!(
        host.env.game_state,
        crate::pl1_save::Pl1GameState::default()
    );
    assert!(!host.env.paused);
    assert!(!host.world.core.ai_drivers.net_game_1316);
    assert!(host.env.ui_events.pending_tree_swings.is_empty());
    assert!(host.env.log.hud_messages.is_empty());
    assert!(
        host.world
            .ai
            .road_net
            .edges
            .iter()
            .all(|e| (e.flags & 512) == 0)
    );
    assert!(
        host.world
            .ai
            .vehicles
            .iter()
            .all(|v| v.active_count == 0 && (v.cost_ratio - 1.0).abs() < 1e-12)
    );
    assert!(host.world.ai.trashboxes.iter().all(|t| t.active_count == 0));
}

#[test]
fn save_game_aborts_without_overwriting_profile_on_non_not_found_stat_error() {
    use openkor_vfs::{Vfs, VfsDirEntry, VfsError, VfsMetadata, VfsReadSeek};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DenyStatVfs {
        inner: Arc<dyn Vfs>,
        wrote_profile: AtomicBool,
    }
    impl Vfs for DenyStatVfs {
        fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
            self.inner.read(path)
        }
        fn open_read(&self, path: &str) -> Result<Box<dyn VfsReadSeek>, VfsError> {
            self.inner.open_read(path)
        }
        fn write(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
            if path.eq_ignore_ascii_case("LOCKED.pl1") {
                self.wrote_profile.store(true, Ordering::SeqCst);
            }
            self.inner.write(path, data)
        }
        fn write_atomic(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
            if path.eq_ignore_ascii_case("LOCKED.pl1") {
                self.wrote_profile.store(true, Ordering::SeqCst);
            }
            self.inner.write_atomic(path, data)
        }
        fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
            if path.eq_ignore_ascii_case("LOCKED.pl1") {
                return Err(VfsError::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    path,
                )));
            }
            self.inner.stat(path)
        }
        fn list_dir(&self, path: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
            self.inner.list_dir(path)
        }
        fn create_dir_all(&self, path: &str) -> Result<(), VfsError> {
            self.inner.create_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), VfsError> {
            self.inner.remove_file(path)
        }
    }

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
    if !dir.join("TRUCK.INI").is_file() {
        return;
    }
    let base_vfs: Arc<dyn Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&dir));
    let wrapped = Arc::new(DenyStatVfs {
        inner: base_vfs,
        wrote_profile: AtomicBool::new(false),
    });
    let mut host = NativeWorldHost::new(Arc::clone(&wrapped) as Arc<dyn Vfs>);
    host.start_new_game("Driver").expect("new game");

    let err = host.save_game("LOCKED.pl1", "slot1");
    assert!(
        err.is_err(),
        "non-NotFound stat error must fail save_game rather than creating a fresh blank .pl1"
    );
    assert!(
        !wrapped.wrote_profile.load(Ordering::SeqCst),
        "save_game must never write over LOCKED.pl1 when stat fails with PermissionDenied"
    );
}

#[test]
fn achievement_signal_bridges_overflow_race_gating_and_reset() {
    use super::ai_bridge::{BorrowedNativeAiHost, SplitNativeAiHost};
    use super::events::WorldAchievementSignal;
    use crate::truck_world::TruckAiHost;
    use openkor_ai::host::{AiAchievementSignal, AiHost};
    use openkor_vfs::MemoryVfs;

    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);

    // 1. TruckAiHost forwards directly via TruckHost::on_achievement_signal.
    {
        let mut adapter = TruckAiHost {
            core: &mut host.world.core,
            host: &mut host.env,
        };
        adapter.on_achievement_signal(AiAchievementSignal::CargoDamaged);
    }

    // 2. BorrowedNativeAiHost buffers DeferredAiAction::OnAchievementSignal.
    {
        let deferred = {
            let mut adapter = BorrowedNativeAiHost::new(&host.world.core, &host.env);
            adapter.on_achievement_signal(AiAchievementSignal::CompetitorArrived);
            adapter.deferred
        };
        host.env
            .flush_deferred_ai(&mut host.world.core, &mut host.world.ai, deferred);
    }

    // 3. SplitNativeAiHost buffers DeferredAiAction::OnAchievementSignal.
    {
        let mut adapter = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
        adapter.on_achievement_signal(AiAchievementSignal::MafiaProtectionPaid);
        let deferred = std::mem::take(&mut adapter.deferred);
        host.env
            .flush_deferred_ai(&mut host.world.core, &mut host.world.ai, deferred);
    }

    // 4. RaceWon gated on singleplayer (`net_game_mode == 0`).
    host.env.input.net_game_mode = 1;
    host.env
        .push_ai_achievement_signal(AiAchievementSignal::RaceWon);
    host.env.input.net_game_mode = 0;
    host.env
        .push_ai_achievement_signal(AiAchievementSignal::RaceWon);

    let drained = host.drain_achievement_signals();
    assert_eq!(
        drained,
        vec![
            WorldAchievementSignal::Ai(AiAchievementSignal::CargoDamaged),
            WorldAchievementSignal::Ai(AiAchievementSignal::CompetitorArrived),
            WorldAchievementSignal::Ai(AiAchievementSignal::MafiaProtectionPaid),
            WorldAchievementSignal::Ai(AiAchievementSignal::RaceWon),
        ]
    );
    assert!(host.drain_achievement_signals().is_empty());

    // 5. Bounded overflow evicts oldest entries (max 256).
    for i in 0..300 {
        host.env
            .push_ai_achievement_signal(AiAchievementSignal::EventBanner { banner_id: i });
    }
    let capped = host.drain_achievement_signals();
    assert_eq!(capped.len(), 256);
    assert_eq!(
        capped.first(),
        Some(&WorldAchievementSignal::Ai(
            AiAchievementSignal::EventBanner { banner_id: 44 }
        ))
    );
    assert_eq!(
        capped.last(),
        Some(&WorldAchievementSignal::Ai(
            AiAchievementSignal::EventBanner { banner_id: 299 }
        ))
    );

    // 6. World unload clears pending signals.
    host.env
        .push_ai_achievement_signal(AiAchievementSignal::TripAborted);
    host.unload_world();
    assert!(host.drain_achievement_signals().is_empty());
}

#[test]
fn tanker_ignition_emits_only_for_fuel_flag_3_on_initial_transition() {
    use super::events::WorldAchievementSignal;
    use crate::catalog::CarTypeRecord;
    use crate::fleet::SpawnMoverParams;
    use crate::player_view::CarSceneEvent;
    use crate::vehicle::{CabDispatchKind, CarEffectState, SpawnVehicleParams, VehicleKind};
    use openkor_math::{Mat3x4, Vec3};
    use openkor_vfs::MemoryVfs;

    // Unit check CarEffectState::start transition semantics.
    let mut eff = CarEffectState::default();
    assert!(eff.start(0.0, 1.0));
    assert!(!eff.start(0.0, 2.0));

    let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
    let mut host = NativeWorldHost::new(vfs);

    // Register two semitrailer types: type 0 = dry semitrailer (category=3, fuel_flag=0),
    // type 1 = fuel tanker (category=3, fuel_flag=3).
    let dry = CarTypeRecord {
        category: 3,
        fuel_flag: 0,
        ..CarTypeRecord::default()
    };
    let tanker = CarTypeRecord {
        category: 3,
        fuel_flag: 3,
        ..CarTypeRecord::default()
    };
    host.world.core.catalog.types.records = vec![dry, tanker];

    let body_dry = host.world.core.fleet.spawn_body(
        &SpawnMoverParams::default(),
        &mut host.world.core.id_pool,
        &mut host.env,
    );
    let body_tank = host.world.core.fleet.spawn_body(
        &SpawnMoverParams::default(),
        &mut host.world.core.id_pool,
        &mut host.env,
    );
    if let Some(b) = host.world.core.fleet.get_mut(body_dry) {
        b.item.mat500 = Mat3x4::translation(Vec3::new(-9.0, 1.0, 1.0));
    }
    if let Some(b) = host.world.core.fleet.get_mut(body_tank) {
        b.item.mat500 = Mat3x4::translation(Vec3::new(-9.0, 1.0, 1.0));
    }
    let dry_id = host.world.core.vehicles.spawn_vehicle(SpawnVehicleParams {
        kind: VehicleKind::Trailer,
        cab_dispatch: CabDispatchKind::PhysicsOnly,
        body: body_dry,
        cab: None,
        car_type: 0,
        resource_id: 0,
    });
    let tank_id = host.world.core.vehicles.spawn_vehicle(SpawnVehicleParams {
        kind: VehicleKind::Trailer,
        cab_dispatch: CabDispatchKind::PhysicsOnly,
        body: body_tank,
        cab: None,
        car_type: 1,
        resource_id: 0,
    });
    if let Some(v) = host.world.core.vehicles.get_mut(dry_id) {
        v.give_way.fire_zone_exposure_secs = 2.0;
        v.give_way.fire_zone_last_time = 10.0;
    }
    if let Some(v) = host.world.core.vehicles.get_mut(tank_id) {
        v.give_way.fire_zone_exposure_secs = 2.0;
        v.give_way.fire_zone_last_time = 10.0;
    }
    host.env.clock.game_time = 10.1;

    let fire_ev = CarSceneEvent::FireZone {
        mask: 1,
        station_mat: Mat3x4::IDENTITY,
    };
    host.world.core.vehicles.car_handle_event(
        dry_id,
        fire_ev,
        &host.world.core.fleet,
        &mut host.world.core.cabs,
        &host.world.core.catalog,
        &mut host.env,
    );
    host.world.core.vehicles.car_handle_event(
        tank_id,
        fire_ev,
        &host.world.core.fleet,
        &mut host.world.core.cabs,
        &host.world.core.catalog,
        &mut host.env,
    );
    // Second FireZone hit on already burning tanker must not re-emit.
    if let Some(v) = host.world.core.vehicles.get_mut(tank_id) {
        v.give_way.fire_zone_exposure_secs = 2.0;
    }
    host.world.core.vehicles.car_handle_event(
        tank_id,
        fire_ev,
        &host.world.core.fleet,
        &mut host.world.core.cabs,
        &host.world.core.catalog,
        &mut host.env,
    );

    assert_eq!(
        host.drain_achievement_signals(),
        vec![WorldAchievementSignal::TankerIgnited { car_id: tank_id }]
    );
}
