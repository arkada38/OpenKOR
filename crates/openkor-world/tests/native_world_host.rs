//! Retail headless integration tests for `NativeWorldHost` (Stage `4d-1b`).
//!
//! Runs purely in-process over `HostFs` / `MemoryVfs` with zero FFI and zero GPU:
//! 1. Boot new game and step 60 frames with finite kinematics and bit-identical determinism
//!    across two independent `NativeWorldHost` instances.
//! 2. Boot saves from an optional local `DRIVER.pl1` inside `OPENKOR_GAME_DIR`,
//!    step 60 frames, and verify `OracleFrameSnapshot` invariants (`world_loaded == 1`,
//!    `truck.is_some()`, `player_car.is_some()`, `players.total_count > 0`, finite kinematics).
//! 3. Save a live world state via `NativeWorldHost::save_game` into an overlay `MemoryVfs`
//!    (leaving retail `..\game` untouched), reload that save into a fresh `NativeWorldHost`,
//!    and step 20 frames cleanly.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use openkor_vfs::{HostFs, MemoryVfs, Vfs, VfsDirEntry, VfsError, VfsMetadata};
use openkor_world::native_host::NativeWorldHost;

const FRAME_STEP_MS: f64 = 1000.0 / 60.0;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn game_dir() -> PathBuf {
    if let Some(env_dir) = std::env::var_os("OPENKOR_GAME_DIR") {
        return PathBuf::from(env_dir);
    }
    repo_root().parent().expect("parent dir").join("game")
}

fn fixture_driver_pl1(gdir: &Path) -> PathBuf {
    gdir.join("DRIVER.pl1")
}

/// Overlay `Vfs` that serves writes and overlaid files from an in-memory `MemoryVfs` while
/// falling back to a read-only `HostFs` for retail game assets (never mutates `..\game`).
#[derive(Debug)]
struct OverlayVfs {
    overlay: MemoryVfs,
    base: HostFs,
}

impl OverlayVfs {
    fn new(base_dir: &Path) -> Self {
        Self {
            overlay: MemoryVfs::new(),
            base: HostFs::with_root(base_dir),
        }
    }
}

impl Vfs for OverlayVfs {
    fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
        match self.overlay.read(path) {
            Ok(data) => Ok(data),
            Err(VfsError::NotFound(_)) => self.base.read(path),
            Err(e) => Err(e),
        }
    }

    fn write(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        self.overlay.write(path, data)
    }

    fn write_atomic(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
        self.overlay.write_atomic(path, data)
    }

    fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
        match self.overlay.stat(path) {
            Ok(meta) => Ok(meta),
            Err(VfsError::NotFound(_)) => self.base.stat(path),
            Err(e) => Err(e),
        }
    }

    fn list_dir(&self, dir: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
        self.base.list_dir(dir)
    }

    fn create_dir_all(&self, dir: &str) -> Result<(), VfsError> {
        self.overlay.create_dir_all(dir)
    }

    fn remove_file(&self, path: &str) -> Result<(), VfsError> {
        self.overlay.remove_file(path)
    }
}

fn assert_finite_snapshot(snap: &openkor_oracle::dump::OracleFrameSnapshot, label: &str) {
    assert_eq!(snap.world_loaded, 1, "{label}: world_loaded must be 1");
    let truck = snap
        .truck
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: expected truck weather snapshot"));
    assert!(
        truck.hour.is_finite() && truck.stillness.is_finite(),
        "{label}: non-finite weather {truck:?}"
    );
    let car = snap
        .player_car
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: expected attached player_car"));
    for (name, arr) in [
        ("pos", car.pos),
        ("vel", car.vel),
        ("angvel", car.angvel),
        ("fwd", car.fwd),
        ("up", car.up),
    ] {
        for v in arr {
            assert!(
                v.is_finite(),
                "{label}: non-finite player_car.{name} = {arr:?}"
            );
        }
    }
    assert!(
        car.fuel.is_finite() && car.wear.is_finite(),
        "{label}: non-finite fuel/wear"
    );
    let players = snap
        .players
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: expected players snapshot"));
    assert!(
        players.total_count > 0,
        "{label}: expected players.total_count > 0"
    );
    assert!(
        !players.logged.is_empty(),
        "{label}: expected at least 1 logged player"
    );
}

#[test]
fn retail_new_game_60_frames_finite_and_deterministic() {
    let gdir = game_dir();
    if !gdir.join("TRUCK.INI").is_file() || !gdir.join("ENV").join("ap.b3d").is_file() {
        return;
    }

    let run_once = || {
        let vfs = Arc::new(OverlayVfs::new(&gdir));
        let mut host = NativeWorldHost::new(vfs);
        host.start_new_game("DRIVER")
            .expect("start_new_game must succeed on retail assets");
        let mut now_ms = 1000.0;
        for _ in 0..60 {
            let _ = host.step_frame(now_ms);
            now_ms += FRAME_STEP_MS;
        }
        host.oracle_frame_snapshot(60, false)
    };

    let snap_a = run_once();
    let snap_b = run_once();
    assert_finite_snapshot(&snap_a, "new_game");
    assert_eq!(
        snap_a, snap_b,
        "two independent NativeWorldHost runs must be bit-identical"
    );
}

#[test]
fn retail_load_helicopter_and_trailer3_60_frames_and_save_roundtrip() {
    let gdir = game_dir();
    let pl1_path = fixture_driver_pl1(&gdir);
    if !gdir.join("TRUCK.INI").is_file()
        || !gdir.join("ENV").join("ap.b3d").is_file()
        || !pl1_path.is_file()
    {
        return;
    }
    let driver_bytes = std::fs::read(&pl1_path).expect("read fixture DRIVER.pl1");

    for save_name in ["Helicopter", "Прицеп3"] {
        let vfs = Arc::new(OverlayVfs::new(&gdir));
        vfs.create_dir_all("SAVE").expect("create SAVE dir");
        vfs.write("SAVE/DRIVER.pl1", &driver_bytes)
            .expect("seed overlay DRIVER.pl1");

        let mut host = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
        host.load_save("SAVE/DRIVER.pl1", save_name)
            .unwrap_or_else(|e| panic!("load_save({save_name:?}) failed: {e}"));

        let mut now_ms = 1000.0;
        for _ in 0..60 {
            let _ = host.step_frame(now_ms);
            now_ms += FRAME_STEP_MS;
        }
        let snap = host.oracle_frame_snapshot(60, false);
        assert_finite_snapshot(&snap, save_name);

        // Save into overlay VFS under a fresh profile path and reload cleanly into a fresh host.
        if save_name == "Helicopter" {
            host.save_game("SAVE/ROUNDTRIP.pl1", "rt_check")
                .expect("save_game into overlay MemoryVfs must succeed");

            let mut host2 = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
            host2
                .load_save("SAVE/ROUNDTRIP.pl1", "rt_check")
                .expect("reload saved game from overlay MemoryVfs must succeed");
            let mut now_ms2 = 1000.0;
            for _ in 0..20 {
                let _ = host2.step_frame(now_ms2);
                now_ms2 += FRAME_STEP_MS;
            }
            let snap2 = host2.oracle_frame_snapshot(20, false);
            assert_finite_snapshot(&snap2, "roundtrip_reload");
        }
    }
}

#[test]
fn review_regressions_terrain_probes_car_models_and_module_rehoming() {
    use openkor_math::{Mat3x4, Vec3};
    use openkor_world::host::SceneHost;

    let gdir = game_dir();
    if !gdir.join("TRUCK.INI").is_file()
        || !gdir.join("ENV").join("ap.b3d").is_file()
        || !gdir.join("ENV").join("aa.b3d").is_file()
    {
        return;
    }

    let vfs = Arc::new(OverlayVfs::new(&gdir));
    let mut host = NativeWorldHost::new(Arc::clone(&vfs) as Arc<dyn Vfs>);
    host.start_new_game("DRIVER")
        .expect("start_new_game must succeed");

    // 1. Regression for Finding #1: terrain raycast must return finite non-NaN point & upward normal.
    let terrain = host
        .env
        .scene
        .terrain
        .as_ref()
        .expect("terrain must be loaded");
    let b = terrain.bounds();
    let mid_x = (b.origin_x + b.max_x) * 0.5;
    let mid_y = (b.origin_y + b.max_y) * 0.5;
    let hit = terrain
        .segment_hit(
            Vec3::new(mid_x, mid_y, 700.0),
            Vec3::new(mid_x, mid_y, 200.0),
            0.0,
        )
        .expect("downward ray over desert terrain center must hit");
    assert!(
        hit.point.x.is_finite()
            && hit.point.y.is_finite()
            && hit.point.z.is_finite()
            && hit.normal.x.is_finite()
            && hit.normal.y.is_finite()
            && hit.normal.z.is_finite()
            && hit.normal.z > 0.0,
        "terrain hit must be finite with upward normal, got {hit:?}"
    );

    // 2. Regression for Findings #7 & #16: retail `CarModels_Load` switches, `.ovl` clusters, `k50_car_cl`.
    let models = &host.world.core.vehicles.car_models;
    let count = host.world.core.catalog.types.active_count();
    let switches_found = models[..count]
        .iter()
        .filter(|m| !m.sub_group_switch_72.is_null())
        .count();
    let clusters_found = models[..count]
        .iter()
        .filter(|m| m.has_cluster_984.iter().any(|&h| h))
        .count();
    assert!(
        switches_found > 0,
        "expected retail hit_*/CollisionKey switches on car models"
    );
    assert!(
        clusters_found > 0,
        "expected retail *_car_cl OVL budgets on car models"
    );
    let k50_sz = host.env.scene.graph.overlay_size("k50_car_cl").unwrap_or(0);
    assert!(k50_sz > 0, "expected positive k50_car_cl OVL budget size");

    // 3. Regression for Finding #4: moving the human player car across modules via `place_world_relink`
    // rehomes its `WorldResourceTable` entry so deactivating the old module does NOT destroy it.
    let pcar = host
        .world
        .core
        .player_view
        .validated_player_car(&host.world.core.vehicles)
        .expect("human player car must be attached");
    let p_res_id = host.world.core.vehicles.get(pcar).unwrap().resource_id;
    let p_mover = *host
        .env
        .car_to_mover
        .get(&pcar)
        .expect("car_to_mover entry");
    let p_node = host
        .env
        .scene
        .mover_instance_node(p_mover)
        .expect("mover instance node");
    let old_mod = host
        .env
        .resources
        .get(p_res_id)
        .and_then(|e| e.module_name.clone())
        .expect("player car must be bound to an initial module");

    // Mount neighbor module `aa` alongside initial module and relink the human car into `room_aa_001`.
    let target_mod = if old_mod.eq_ignore_ascii_case("aa") {
        "ap"
    } else {
        "aa"
    };
    let target_cid = host
        .env
        .scene
        .graph
        .mount_cluster_from_vfs(
            vfs.as_ref(),
            target_mod,
            &format!("ENV/{target_mod}.b3d"),
            Some(&format!("ENV/{target_mod}.res")),
            None,
        )
        .expect("mount neighbor cluster");
    let target_room_id = host
        .env
        .scene
        .graph
        .rooms()
        .iter()
        .copied()
        .find(|&rid| {
            host.env
                .scene
                .graph
                .node(rid)
                .is_some_and(|n| n.alive && n.cluster == target_cid)
        })
        .expect("mounted neighbor cluster must have at least one room");
    let target_room = openkor_world::native_scene::NativeSceneAdapter::encode_node(target_room_id);
    host.env
        .place_world_relink(p_node, target_room, Mat3x4::IDENTITY, false);
    assert_eq!(
        host.env
            .resources
            .get(p_res_id)
            .and_then(|e| e.module_name.as_deref()),
        Some(target_mod),
        "human player car resource must be rehomed to target module"
    );
}

#[test]
fn room_al_012_closed_loop_quad_does_not_block_driving_or_911() {
    let gdir = game_dir();
    if !gdir.join("ENV/al.b3d").exists() {
        return;
    }
    let vfs = Arc::new(OverlayVfs::new(&gdir));
    let mut host = NativeWorldHost::new(vfs);
    host.start_new_game("TestDriver").expect("start_new_game");

    let pcar = host
        .world
        .core
        .player_view
        .validated_player_car(&host.world.core.vehicles)
        .expect("player car");
    let body = host.world.core.vehicles.get(pcar).unwrap().body;

    // Drive north from `room_al_011` (`-1950, -3165`) across the `room_al_012` boundary past
    // `(-1944, -3144)` where a closed-loop degenerate shoulder quad `[A, B, C, A]` previously
    // formed a room-wide invisible plane under `HullScene` `SPHERE_SWEEP`.
    host.ui_teleport_to_xyz(-1950.0, -3165.0, 46.0, 0.0, true);
    let mut now_ms = 0.0_f64;
    let gas_vk = host.env.input.bindings.primary_keys[0] as usize;
    host.env.input.set_key(gas_vk, true);
    for _ in 0..360 {
        now_ms += FRAME_STEP_MS;
        host.step_frame(now_ms);
    }
    host.env.input.set_key(gas_vk, false);

    let b = host.world.core.fleet.get(body).unwrap();
    let m = b.active_matrix();
    let speed = (f64::from(b.item.vel[0]).powi(2) + f64::from(b.item.vel[1]).powi(2)).sqrt();
    assert!(
        m.m[10] > -3140.0 && speed > 5.0,
        "truck must drive cleanly through room_al_012 without hitting phantom plane: pos=({:.2},{:.2},{:.2}) speed={speed:.2}",
        m.m[9],
        m.m[10],
        m.m[11]
    );

    // Calling 911 in `room_al_012` must place the truck freely on the road and allow driving away.
    let _ = host.ui_call_911_recovery(true);
    let start_pos = host.world.core.fleet.get(body).unwrap().active_matrix();
    host.env.input.set_key(gas_vk, true);
    for _ in 0..90 {
        now_ms += FRAME_STEP_MS;
        host.step_frame(now_ms);
    }
    let end_pos = host.world.core.fleet.get(body).unwrap().active_matrix();
    let moved = ((end_pos.m[9] - start_pos.m[9]).hypot(end_pos.m[10] - start_pos.m[10])) as f64;
    assert!(
        moved > 1.5,
        "truck must accelerate freely after 911 recovery in room_al_012, moved={moved:.2} m"
    );
}

#[test]
fn dev053_gas_station_close_pass_does_not_detonate_while_direct_ram_does() {
    let gdir = game_dir();
    if !gdir.join("ENV/ae.b3d").exists() {
        return;
    }
    let vfs = Arc::new(OverlayVfs::new(&gdir));
    let mut host = NativeWorldHost::new(vfs);
    host.start_new_game("PumpTestDriver")
        .expect("start_new_game");

    let pcar = host
        .world
        .core
        .player_view
        .validated_player_car(&host.world.core.vehicles)
        .expect("player car");
    let pbody = host.world.core.vehicles.get(pcar).unwrap().body;
    let gas_vk = host.env.input.bindings.primary_keys[0] as usize;
    let mut now_ms = 0.0_f64;

    // 1. Close parallel pass past `ae_032` pumps (`x = 364.0, y = 742 / 750 / 759, z = 5.0`)
    //    at `dx = +1.5 m` (`x = 365.5`): previously blew up pump 2 at `y = 735.6` despite
    //    passing beside the pump; with DEV-053 the truck physically brushes the pumps at > 5 m/s
    //    and advances past `y = 750` without detonating the station.
    host.ui_teleport_to_xyz(365.5, 720.0, 5.8, 0.0, false);
    host.env.ui_events.pending_gas_pump_explosions.clear();
    host.env.input.set_key(gas_vk, true);
    let mut max_spd = 0.0_f32;
    for _ in 0..600 {
        now_ms += FRAME_STEP_MS;
        host.step_frame(now_ms);
        let b = host.world.core.fleet.get(pbody).unwrap();
        max_spd = max_spd.max(b.item.vel[0].hypot(b.item.vel[1]));
        if b.active_matrix().m[10] > 768.0 {
            break;
        }
    }
    host.env.input.set_key(gas_vk, false);
    let end_y = host.world.core.fleet.get(pbody).unwrap().active_matrix().m[10];
    assert!(
        end_y > 750.0 && max_spd > 5.0,
        "truck must drive at > 5 m/s past the ae_032 pumps (y=742..750), ended at y={end_y:.2} max_spd={max_spd:.1}"
    );
    assert!(
        host.env.ui_events.pending_gas_pump_explosions.is_empty(),
        "close parallel pass beside ae_032 pump must NOT detonate gas station"
    );

    // 2. Direct frontal ram into `ae_032` pump 1 (`x = 364.0, y = 750.0`) from the west apron
    //    (heading +X, `yaw = -pi/2`, so no canopy pillar blocks the pump — pillar is at y = 749.0):
    //    MUST reliably detonate the gas station.
    host.ui_teleport_to_xyz(340.0, 750.0, 5.8, -core::f32::consts::FRAC_PI_2, false);
    host.env.ui_events.pending_gas_pump_explosions.clear();
    host.env.input.set_key(gas_vk, true);
    let mut detonated = false;
    let mut max_x = 340.0_f32;
    let mut max_spd = 0.0_f32;
    for _ in 0..300 {
        now_ms += FRAME_STEP_MS;
        host.step_frame(now_ms);
        let b = host.world.core.fleet.get(pbody).unwrap();
        let m = b.active_matrix();
        max_x = max_x.max(m.m[9]);
        max_spd = max_spd.max(b.item.vel[0].hypot(b.item.vel[1]));
        if !host.env.ui_events.pending_gas_pump_explosions.is_empty() {
            detonated = true;
            break;
        }
    }
    host.env.input.set_key(gas_vk, false);
    let end_m = host.world.core.fleet.get(pbody).unwrap().active_matrix();
    assert!(
        detonated,
        "direct frontal ram into ae_032 pump 1 must detonate gas station (end=({:.2},{:.2}), max_x={max_x:.2}, max_spd={max_spd:.1})",
        end_m.m[9], end_m.m[10]
    );
}
