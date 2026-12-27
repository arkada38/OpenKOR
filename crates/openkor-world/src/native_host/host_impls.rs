use crate::ai_driver::{AiDriverHost, AiVehicleId};
use crate::host::{
    HostNodeHandle, SceneFxEvent, SceneHost, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind,
    SharpPointGroup, TruckHost, WorldEventItem,
};
use crate::ids::{MoverId, TruckCarId};
use crate::native_scene::NativeSceneAdapter;
use crate::player_view::{CarSceneEvent, VehicleHost, VehicleSoundEvent};
use crate::resource_table::ModuleResState;
use crate::truck_world::TruckCore;
use openkor_ai::host::{AiDiagnostic, FinishEventInfo};
use openkor_ai::ids::{PlayerId, VehicleId};
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};
use openkor_scene::FaderSpawnDesc;

use super::ai_bridge::{BorrowedNativeAiHost, DeferredAiAction, SplitNativeAiHost};
use super::env::NativeHostEnv;
use super::events::{
    AiBumpHornEvent, CrashBurstVisualEvent, DebrisBurstVisualEvent, GasStationExplosionProcess,
    GasStationPumpStage, MineExplosionVisualEvent, PendingTreeKnock, SkidFxVisualEvent,
    TrailFollowVisualEvent, TreeSwingVisualEvent, UiMovieKind, UiNoticeCardEvent,
    WheelSprayVisualEvent,
};
use super::types::VIDEO_MODE_FREE_THRESHOLDS;

/// Retail world-down gravity vector (`(0, 0, -9.8)`).
const RETAIL_GRAVITY: Vec3 = Vec3::new(0.0, 0.0, -9.8);

// ---------------------------------------------------------------------------
// Trait Implementations on `NativeHostEnv` (`TruckHost`, `SceneHost`,
// `VehicleHost`, `AiDriverHost`)
// ---------------------------------------------------------------------------

impl TruckHost for NativeHostEnv {
    fn game_time(&mut self) -> f64 {
        self.clock.game_time
    }
    fn frame_time(&mut self) -> f64 {
        self.clock.frame_time
    }
    fn main_view_time(&mut self) -> f64 {
        self.clock.main_view_time
    }
    fn main_view_dt(&mut self) -> f64 {
        self.clock.main_view_dt
    }
    fn rng_i32(&mut self) -> i32 {
        self.next_rng_i32()
    }
    fn fatal(&mut self, msg: &str) {
        self.log.fatal_message = Some(msg.to_owned());
    }
    fn sys_log(&mut self, _label: &str, _value: i32) {}

    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        radius: f32,
    ) -> Option<SceneQueryHit> {
        self.scene.query_scene(kind, skip, room, from, to, radius)
    }
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        old_pos: Vec3,
        new_pos: Vec3,
    ) -> Option<HostNodeHandle> {
        self.scene.query_room_transition(room, old_pos, new_pos)
    }
    fn scene_find_node(
        &mut self,
        root: HostNodeHandle,
        name: &str,
        fail_if_missing: bool,
    ) -> HostNodeHandle {
        let h = self.scene.find_node(root, name);
        if fail_if_missing && h.is_null() {
            self.fatal(&format!("missing scene node '{name}'"));
        }
        h
    }
    fn node_room_name(&mut self, node: HostNodeHandle) -> Option<String> {
        self.scene.node_name(node)
    }
    fn switch_select(&mut self, node: HostNodeHandle, idx: i32, _checked: bool) {
        self.scene.switch_select(node, idx);
    }

    fn read_resource_entry(&self, resource_id: i32) -> Option<(String, Vec<u8>)> {
        self.read_res_entry(resource_id)
    }

    fn on_radio_command(&mut self, core: &mut TruckCore, ai: &mut AiWorld, cmd: i32) {
        self.ui_events.push_radio_cmd(cmd);
        let Some(car) = core.player_view.validated_player_car(&core.vehicles) else {
            return;
        };
        let Some(pid) = core.vehicles.get(car).and_then(|v| v.player) else {
            return;
        };
        let deferred = {
            let mut ai_host = BorrowedNativeAiHost::new(core, self);
            match cmd {
                2 => {
                    let _ = ai.clean_before_law(pid, &mut ai_host);
                }
                3 => {
                    let _ = ai.mafia_attack(pid, &mut ai_host);
                }
                _ => {}
            }
            ai_host.deferred
        };
        match cmd {
            2 => self.ui_events.push_movie(UiMovieKind::Arrest),
            3 => {
                // Distinguish cargo seizure (`event_id == 21`, `trml.bne`) vs money tribute (`trmm.bne`)
                // directly from `mafia_attack`'s emitted banner before flushing deferred actions.
                let seized_cargo = deferred.iter().any(|act| {
                    matches!(act, DeferredAiAction::ShowEventBanner { event_id: 21, .. })
                });
                self.ui_events.push_movie(if seized_cargo {
                    UiMovieKind::MafiaCargo
                } else {
                    UiMovieKind::MafiaMoney
                });
            }
            _ => {}
        }
        self.flush_deferred_ai(core, ai, deferred);
    }

    fn bullet_fly(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        skip_body: Option<MoverId>,
        power: f32,
    ) {
        self.handle_bullet_fly(core, ai, room, from, to, skip_body, power);
    }

    fn ai_game_time(&self) -> f64 {
        self.clock.main_view_time
    }
    fn road_level(&self) -> i32 {
        self.road_level
    }
    fn vehicle_flag_4012(&self, vehicle: VehicleId) -> bool {
        self.resources
            .get(vehicle.raw() as i32)
            .and_then(|e| e.module_name.as_deref())
            .and_then(|m| self.resources.module_state(m))
            == Some(ModuleResState::ActiveInScene)
    }
    fn vehicle_time_over(&self, vehicle: Option<VehicleId>) -> bool {
        let now = self.resources.total_bytes;
        if let Some(vid) = vehicle
            && let Some(e) = self.resources.get(vid.raw() as i32)
            && now >= e.size
        {
            return true;
        }
        now >= VIDEO_MODE_FREE_THRESHOLDS[self.video_mode.min(4)]
    }
    fn way_point_count(&self) -> usize {
        self.way_points.len()
    }
    fn way_point(&self, index: usize) -> Option<([f32; 3], Option<VehicleId>)> {
        self.live_way_point(index)
    }

    fn update_switch(&mut self, _module: &str, switch: &str, state: i32) {
        let node = self.scene.find_node(HostNodeHandle::NULL, switch);
        if !node.is_null() {
            self.scene.switch_select(node, state);
        }
    }
    fn show_screen_message(&mut self, message: &str) {
        self.log.push_screen_message(message.to_owned());
    }
    fn show_event_banner(&mut self, event_id: i32, value: f64, message: &str) {
        self.ui_events.push_notice(UiNoticeCardEvent::EventBanner {
            event_id,
            value: value.round() as i32,
            message: message.to_owned(),
            fine_limit: self.last_fine_limit,
            fine_speed: self.last_fine_speed,
        });
    }
    fn on_diagnostic(&mut self, diag: AiDiagnostic) {
        self.log.push_diagnostic(diag);
    }
    fn on_loading_step(&mut self) {}
    fn on_hud_message(&mut self, message: &str) {
        self.log.push_hud_message(message.to_owned());
    }
    fn on_road_discovered(&mut self, _kind: i32, _edge_id: i32) {
        self.ui_events.map_roads_dirty = true;
    }
    fn on_service_sound(&mut self, sound_id: u32) {
        self.update_hazard_entry_state(sound_id as i32 + 4000, 0, true, true);
    }
    fn on_ambush_light(&mut self, is_police: bool, light_id: u32, state: i32) {
        let base = if is_police { 2000 } else { 1000 };
        self.update_hazard_entry_state(light_id as i32 + base, state, false, true);
    }
    fn on_net_send(&mut self, msg_id: u32, payload: &[u8]) {
        self.mp_on_ai_net_send(msg_id, payload);
    }
    fn net_poll_peers(&mut self) -> (u32, Vec<u32>) {
        self.mp_poll_peers()
    }

    fn vehicle_load_resource(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        vehicle: VehicleId,
    ) {
        let id = vehicle.raw() as i32;
        if self.resources.get(id).is_some_and(|e| !e.is_locked()) {
            self.charge_resource_entry(core, ai, id);
        }
    }
    fn vehicle_release(&mut self, core: &mut TruckCore, ai: &mut AiWorld, vehicle: VehicleId) {
        let id = vehicle.raw() as i32;
        if self.resources.get(id).is_some_and(|e| e.is_locked()) {
            self.unload_resource_entry(core, ai, id);
        }
    }
    fn on_present_changed(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        present_id: u32,
        added: bool,
    ) {
        self.handle_present_changed(core, ai, present_id, added);
    }
    fn on_ai_event(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        player: PlayerId,
        kind: i32,
        arg: i64,
    ) -> i32 {
        self.handle_ai_event(core, ai, player, kind, arg)
    }
    fn on_apply_cargo(&mut self, core: &mut TruckCore, ai: &mut AiWorld) {
        self.handle_apply_cargo(core, ai);
    }
    fn on_player_finish_event(
        &mut self,
        _core: &mut TruckCore,
        ai: &mut AiWorld,
        player: PlayerId,
        info: Option<&FinishEventInfo>,
    ) {
        self.record_player_finish_event(ai, player, info);
    }

    fn on_achievement_signal(&mut self, signal: openkor_ai::AiAchievementSignal) {
        self.push_ai_achievement_signal(signal);
    }

    fn fader_spawn_light(&mut self, desc: FaderSpawnDesc) -> Option<i32> {
        let handle = self.next_fader_handle;
        self.next_fader_handle = self.next_fader_handle.saturating_add(1);
        let owner_cluster = NativeSceneAdapter::decode_node(self.scene.camera_room)
            .and_then(|r| self.scene.graph.node(r))
            .map(|n| n.cluster)
            .unwrap_or(openkor_scene::ClusterId(0));
        let light_id = self.scene.graph.spawn_dynamic_light(
            owner_cluster,
            "ThrowLamp",
            openkor_formats::b3d::B3dLightKind::Point,
            desc.pos,
            Vec3::ZERO,
            desc.color,
            desc.rgb,
            true,
        );
        self.fader_lights
            .insert(handle, NativeSceneAdapter::encode_node(light_id));
        Some(handle)
    }

    fn fader_set_light_alpha(&mut self, handle: i32, alpha: f32) {
        if let Some(&nh) = self.fader_lights.get(&handle)
            && let Some(nid) = NativeSceneAdapter::decode_node(nh)
        {
            let _ = self.scene.graph.set_light_alpha(nid, alpha);
        }
    }

    fn fader_destroy_light(&mut self, handle: i32) {
        if let Some(nh) = self.fader_lights.remove(&handle)
            && let Some(nid) = NativeSceneAdapter::decode_node(nh)
        {
            let _ = self.scene.graph.detach_node(nid);
            let _ = self.scene.graph.destroy_dynamic_node(nid);
        }
    }
}

impl SceneHost for NativeHostEnv {
    fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.scene.node_root(node)
    }
    fn node_parent(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.scene.node_parent(node)
    }
    fn node_name(&mut self, node: HostNodeHandle) -> Option<String> {
        self.scene.node_name(node)
    }
    fn query_room_transition(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> Option<HostNodeHandle> {
        self.scene.query_room_transition(room, from, to)
    }
    fn lookup_room_with_flag(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> (Option<HostNodeHandle>, bool) {
        self.scene.lookup_room_with_flag(room, from, to)
    }
    fn node_get_local_matrix(&mut self, node: HostNodeHandle) -> Mat3x4 {
        self.scene.node_local_matrix(node)
    }
    fn node_get_world_matrix(&mut self, node: HostNodeHandle) -> Mat3x4 {
        self.scene.node_world_matrix(node)
    }
    fn node_apply_matrix(&mut self, node: HostNodeHandle, mat: Mat3x4, _checked: bool) {
        self.scene.node_apply_matrix(node, mat);
    }
    fn place_world_relink(
        &mut self,
        node: HostNodeHandle,
        room: HostNodeHandle,
        mat: Mat3x4,
        out_of_world: bool,
    ) {
        let (old_mod, new_mod) = self.scene.place_world_relink(node, room, mat, out_of_world);
        // Retail `MoverShell_AttachResource` / `Obj_AttachResource` (`truck_entity_shells.cpp:180-203`):
        // rehome human player cars, trailers, copters, and scenery on module change; skip
        // single-player AI vehicles (`ai_logged_cars && !human_cars`) so `AiWorld` retains ownership.
        if !out_of_world
            && old_mod != new_mod
            && let Some(ref target_mod) = new_mod
            && let Some(mover) = self.scene.mover_for_node(node)
            && let Some(&(rid, car_opt)) = self.mover_to_res.get(&mover)
        {
            let is_non_human_ai = car_opt.is_some_and(|cid| {
                (self.ai_logged_cars.contains(&cid) || self.police_cars.contains(&cid))
                    && !self.human_cars.contains(&cid)
            });
            if !is_non_human_ai {
                let _ = self.resources.bind_module(rid, target_mod);
            }
        }
    }
    fn switch_select(&mut self, node: HostNodeHandle, idx: i32, _checked: bool) {
        self.scene.switch_select(node, idx);
    }
    fn query_scene(
        &mut self,
        kind: SceneQueryKind,
        skip: Option<MoverId>,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        radius: f32,
    ) -> Option<SceneQueryHit> {
        self.scene.query_scene(kind, skip, room, from, to, radius)
    }
    fn game_time(&mut self) -> f64 {
        self.clock.game_time
    }
    fn frame_time(&mut self) -> f64 {
        self.clock.frame_time
    }
    fn main_view_time(&mut self) -> f64 {
        self.clock.main_view_time
    }
    fn main_view_dt(&mut self) -> f64 {
        self.clock.main_view_dt
    }
    fn rng_i32(&mut self) -> i32 {
        self.next_rng_i32()
    }
    fn gravity(&self) -> Vec3 {
        RETAIL_GRAVITY
    }
    fn restitution(&self) -> f32 {
        self.restitution
    }
    fn camera_matrix(&self) -> Mat3x4 {
        self.scene.camera_matrix
    }
    fn is_net_guest(&self) -> bool {
        false
    }
    fn on_fx_event(&mut self, event: SceneFxEvent) {
        let SceneFxEvent::DebrisBurst {
            pos,
            normal,
            vel,
            size,
            count,
            speed,
            kind,
        } = event;
        self.ui_events.push_debris(DebrisBurstVisualEvent {
            pos,
            normal,
            vel,
            size,
            count,
            speed,
            kind,
        });
    }
    fn on_knock_over_node(&mut self, cmd: SceneKnockOverCmd) {
        // Retail `Item_KnockOver` (`moving_items.cpp`) + `Bridge_OnSceneFx` case 1:
        // - `kind == 5` (radar) and `kind == 6` (street lamp) disable/break on ANY tilting hit.
        // - Hiding `sign_obj` and `kind == 4` (`TL_operative -> 0`) run only when `cmd.over` is true.
        // - `Mk_Prefixed` strips mandatory `"e_"` from `sign_obj->parent` ONLY.
        let switch_stripped_child =
            |scene: &mut NativeSceneAdapter, child_name: &str, slot: i32| {
                let Some(parent_name) = scene.node_name(scene.node_parent(cmd.sign_obj)) else {
                    return;
                };
                let Some(stripped) = parent_name
                    .strip_prefix("e_")
                    .or_else(|| parent_name.strip_prefix("E_"))
                else {
                    return;
                };
                if stripped.is_empty() {
                    return;
                }
                let base = scene.find_node(HostNodeHandle::NULL, stripped);
                if !base.is_null() {
                    let sw = scene.find_node(base, child_name);
                    if !sw.is_null() {
                        scene.switch_select(sw, slot);
                    }
                }
            };
        match cmd.kind {
            5 => {
                // Speed radar pole: permanently disable radar fines + break head (`RadarHeadOn -> 1`).
                if let Some(item) = self.world_items.get_mut(&cmd.extra_id)
                    && item.kind == 3
                {
                    item.state = -1;
                }
                self.sync_hazard_node_state(cmd.extra_id);
                switch_stripped_child(&mut self.scene, "RadarHeadOn", 1);
            }
            6 => {
                // Street lamp pole: turn off scene light, hide bulb glow, break head (`FonarHeadOn -> 1`).
                if !cmd.extra_names.0.is_empty()
                    && let Some(lid) = self.scene.graph.find_by_name(&cmd.extra_names.0)
                {
                    self.scene.graph.set_light_enabled(lid, false);
                }
                if !cmd.extra_names.1.is_empty()
                    && let Some(gid) = self.scene.graph.find_by_name(&cmd.extra_names.1)
                {
                    let _ = self.scene.graph.set_node_hidden(gid, true);
                }
                switch_stripped_child(&mut self.scene, "FonarHeadOn", 1);
            }
            _ => {}
        }
        if cmd.over {
            if let Some(sign_nid) = NativeSceneAdapter::decode_node(cmd.sign_obj) {
                let _ = self.scene.graph.set_node_hidden(sign_nid, true);
            }
            if cmd.kind == 4 {
                // Traffic light pole: turn off operating lights (`TL_operative -> 0`).
                switch_stripped_child(&mut self.scene, "TL_operative", 0);
            }
        }
    }
    fn on_fatal(&mut self, msg: &str) {
        self.log.fatal_message = Some(msg.to_owned());
    }
    fn query_sharp_points(
        &mut self,
        room: HostNodeHandle,
        center: Vec3,
        radius: f32,
    ) -> Vec<SharpPointGroup> {
        self.scene.query_sharp_points(room, center, radius)
    }
    fn on_gate_passed(&mut self, room: HostNodeHandle, pos: Vec3, gate_slot: i32) -> bool {
        // Retail `Item_OnMessage` (`msg=2, kind=3`) -> `Light_Set(room, pos, Rec_GetValue32)` ->
        // `Gate_Passed(res_id, slot)` (`src/truck/helicopter.cpp:510-543`, `effects.cpp:5080-5751`):
        // locates the exact gas station (`row == 4`, `anmobj0004xxx`) via Event `32` (`benzo_number`)
        // and triggers the 3-pump `BlowProcessBenzo` chain explosion.
        let Some(rid) = NativeSceneAdapter::decode_node(room) else {
            return false;
        };
        let Some(res_id) = self
            .scene
            .graph
            .probe_walk(rid, pos)
            .into_iter()
            .find_map(|m| (m.a == 32).then_some(m.b))
        else {
            return false;
        };
        let side = gate_slot.clamp(0, 2);
        let mask = 3i32 << (side * 2);
        let Some((lit_mask, mut node, item_name)) = self
            .world_items
            .get(&res_id)
            .filter(|it| it.kind == 4)
            .map(|it| (it.lit_mask, it.node, it.item_name.clone()))
        else {
            return false;
        };
        if (lit_mask & mask) != 0 {
            return false;
        }
        let already_active = self
            .active_gas_explosions
            .iter()
            .any(|p| p.res_id == res_id);
        if already_active {
            return false;
        }
        if node.is_null() && !item_name.is_empty() {
            node = self.scene.find_node(HostNodeHandle::NULL, &item_name);
            if let Some(it) = self.world_items.get_mut(&res_id) {
                it.node = node;
            }
        }
        let station_mat = NativeSceneAdapter::decode_node(node)
            .and_then(|nid| match self.scene.graph.node(nid).map(|n| &n.kind) {
                Some(openkor_scene::SceneNodeKind::Instance {
                    transform_node: Some(xid),
                    ..
                }) => Some(openkor_scene::node_world_matrix(&self.scene.graph, *xid).0),
                _ => None,
            })
            .unwrap_or_else(|| Mat3x4::translation(pos));

        let order: [i32; 3] = match side {
            0 => [0, 1, 2],
            2 => [2, 1, 0],
            _ => {
                if self.next_fx_rand01() < 0.5 {
                    [1, 0, 2]
                } else {
                    [1, 2, 0]
                }
            }
        };
        let mut jitter = || (self.next_fx_rand01() - self.next_fx_rand01()) * 1.5;
        let t1 = (4.0 + jitter()).max(1.5);
        let t2 = (8.0 + jitter()).max(t1 + 1.5);
        let times = [0.0_f32, t1, t2];

        let was_unlit = lit_mask == 0;
        self.active_gas_explosions.push(GasStationExplosionProcess {
            res_id,
            station_mat,
            elapsed: 0.0,
            pumps: [
                GasStationPumpStage {
                    pump_id: order[0],
                    detonate_time: times[0],
                    detonated: false,
                    mark_burning_ticks: None,
                    fire_spawned: false,
                    notify_remaining: None,
                },
                GasStationPumpStage {
                    pump_id: order[1],
                    detonate_time: times[1],
                    detonated: false,
                    mark_burning_ticks: None,
                    fire_spawned: false,
                    notify_remaining: None,
                },
                GasStationPumpStage {
                    pump_id: order[2],
                    detonate_time: times[2],
                    detonated: false,
                    mark_burning_ticks: None,
                    fire_spawned: false,
                    notify_remaining: None,
                },
            ],
        });
        was_unlit
    }
    fn on_sign_swing(&mut self, sign_obj: HostNodeHandle, impulse: Vec3) {
        // Retail `Sign_Swing` + `Ratio_Over15000` + `Object_HandToHook`
        // (`src/engine/media.cpp:732, 4060-4100, 4871-4881`):
        // only knocks down a `$$TreeGenerator1` tree when `|impulse| / radius > 15000.0`.
        let Some(tree_nid) = NativeSceneAdapter::decode_node(sign_obj) else {
            return;
        };
        if !self.scene.has_tree_line_node(tree_nid) {
            return;
        }
        let Some((cluster, base, radius, flags)) = self.scene.graph.node(tree_nid).and_then(|n| {
            let openkor_scene::SceneNodeKind::Callback { test_fn, info, .. } = &n.kind else {
                return None;
            };
            (n.alive && test_fn == "$$TreeGenerator1" && n.sphere.radius > 0.05).then_some((
                n.cluster,
                n.sphere.center,
                n.sphere.radius,
                info.a as u32,
            ))
        }) else {
            return;
        };
        let imp_len = impulse.length() as f32;
        if crate::le_or_unordered(f64::from(imp_len) / f64::from(radius), 15_000.0) {
            if impulse.x.is_finite() && impulse.y.is_finite() && imp_len > 1.0 {
                self.ui_events.push_tree_swing(TreeSwingVisualEvent {
                    tree_node: tree_nid,
                    impulse_xy: [impulse.x, impulse.y],
                    radius,
                });
            }
            return;
        }
        let Some(line_nid) = self.scene.take_tree_line_node(tree_nid) else {
            return;
        };
        // Immediately disable static collider & static tree visual so subsequent substeps
        // in the same frame cannot re-hit the felled trunk.
        let _ = self.scene.graph.set_node_hidden(line_nid, true);
        let _ = self.scene.graph.set_node_hidden(tree_nid, true);
        let room = NativeSceneAdapter::encode_node(self.scene.graph.node_root(tree_nid));
        self.pending_tree_knocks.push(PendingTreeKnock {
            tree_node: tree_nid,
            line_node: line_nid,
            cluster,
            room,
            base,
            radius,
            flags,
            impulse,
        });
    }
    fn scene_find_node(&mut self, root: HostNodeHandle, name: &str) -> HostNodeHandle {
        self.scene.find_node(root, name)
    }
    fn node_owner(&mut self, node: HostNodeHandle) -> HostNodeHandle {
        self.scene.node_owner(node)
    }
    fn bind_mover_collision_switch(
        &mut self,
        mover: MoverId,
        switch_node: HostNodeHandle,
        slot: i32,
    ) {
        self.scene.set_mover_hit_switch(mover, switch_node, slot);
    }
    fn on_tanker_ignited(&mut self, car_id: TruckCarId) {
        self.ui_events.push_achievement_signal(
            super::events::WorldAchievementSignal::TankerIgnited { car_id },
        );
    }
}

impl VehicleHost for NativeHostEnv {
    fn screen_size(&self) -> (i32, i32) {
        self.input.screen_size
    }
    fn control_sliders_pct(&self) -> (i16, i16) {
        (self.input.pedal_sens_pct, self.input.grip_ease_pct)
    }
    fn controls_auto_gearbox(&self) -> i32 {
        self.input.auto_gearbox
    }
    fn net_game_mode(&self) -> i32 {
        self.input.net_game_mode
    }
    fn on_car_net_send(&mut self, bytes: &[u8]) {
        if self.mp_sync.is_some() && !bytes.is_empty() {
            self.pending_mp_car_net_sends.push(bytes.to_vec());
        }
    }
    fn net_player_count(&self) -> i32 {
        self.input.net_player_count
    }
    fn full_sim_enabled(&self) -> bool {
        self.input.full_sim_enabled
    }
    fn has_3d_cab_view(&self) -> bool {
        self.input.has_3d_cab_view
    }
    fn camera_view_angle(&self) -> f32 {
        self.input.camera_view_angle
    }
    fn dev_cheat_source_allowed(&self) -> bool {
        true
    }
    fn action_state(&self, action_id: i32) -> i32 {
        self.input.action_pressed(action_id)
    }
    fn key_profile_flag_692(&self) -> i32 {
        self.input.key_profile_flag_692
    }
    fn read_resource_entry(&self, resource_id: i32) -> Option<(String, Vec<u8>)> {
        self.read_res_entry(resource_id)
    }
    fn query_light_set_events(&mut self, room: HostNodeHandle, pos: Vec3) -> Vec<CarSceneEvent> {
        let items = &self.world_items;
        let res = &self.resources;
        self.scene.query_light_set_events(
            room,
            pos,
            |id| {
                items.get(&id).map_or_else(
                    || {
                        res.get(id)
                            .and_then(|e| {
                                (e.data.len() >= 8).then(|| {
                                    i32::from_le_bytes([e.data[4], e.data[5], e.data[6], e.data[7]])
                                })
                            })
                            .unwrap_or(0)
                            != 0
                    },
                    |it| it.state != 0,
                )
            },
            |id| {
                let Some(it) = items.get(&id) else {
                    return (-1, Mat3x4::IDENTITY);
                };
                let node = if it.node.is_null() && !it.item_name.is_empty() {
                    self.scene.find_node(HostNodeHandle::NULL, &it.item_name)
                } else {
                    it.node
                };
                (it.lit_mask, self.scene.node_world_matrix(node))
            },
        )
    }
    fn query_shape_overlap(&mut self, car: TruckCarId, room: HostNodeHandle, mat: &Mat3x4) -> bool {
        let skip = self.car_to_mover.get(&car).copied();
        self.scene.query_shape_overlap(skip, room, mat)
    }
    fn on_view_set_camera(&mut self, room: HostNodeHandle, mat: &Mat3x4) {
        if !room.is_null() {
            self.scene.camera_room = room;
        }
        self.scene.camera_matrix = *mat;
    }
    fn on_sound_event(&mut self, event: VehicleSoundEvent) {
        self.log.push_sound_event(event);
    }
    fn on_mine_explode(&mut self, mine_id: i32) {
        self.mine_explosion_count = self.mine_explosion_count.saturating_add(1);
        // Retail `Mine_ExplodeVisual` (`helicopter.cpp:796-819`): transition ONLY the hit
        // mine instance (`mine_id`) from state `1 -> 2` and detach its collision instance so
        // sibling mines sharing `"AnmObj0001"` remain armed.
        let armed_local_node = self.world_items.get(&mine_id).and_then(|item| {
            (item.kind == 1 && item.is_local != 0 && item.state == 1).then_some(item.node)
        });
        if let Some(item_node) = armed_local_node {
            let explode_pos = self.mine_explode_world_pos(mine_id, item_node);
            self.update_hazard_entry_state(mine_id, 2, false, true);
            if let Some(pos) = explode_pos {
                self.ui_events
                    .push_mine_explosion(MineExplosionVisualEvent { pos });
            }
        }
    }
    fn on_camera_mode_changed(&mut self, camera_mode: i32) {
        self.game_state.cam_mode = camera_mode;
    }
    fn on_trail_follow(
        &mut self,
        wheel_idx: usize,
        speed: f32,
        trail_kind: i32,
        hit: &SceneQueryHit,
    ) {
        if hit.point.x.is_finite() && hit.point.y.is_finite() && hit.point.z.is_finite() {
            self.ui_events.push_trail(TrailFollowVisualEvent {
                wheel_idx,
                width: speed.clamp(0.15, 2.0),
                trail_kind,
                point: hit.point,
                normal: if hit.normal.length_sq() > 1e-4 {
                    hit.normal.normalized()
                } else {
                    Vec3::new(0.0, 0.0, 1.0)
                },
                game_time: self.clock.game_time,
            });
        }
    }
    fn on_skid_fx(&mut self, point: Vec3, vel: Vec3) {
        if point.x.is_finite() && point.y.is_finite() && point.z.is_finite() {
            self.ui_events
                .push_skid_fx(SkidFxVisualEvent { point, vel });
            if vel.x.is_finite() && vel.y.is_finite() && vel.z.is_finite() {
                self.mp_broadcast_sparks_throttled(
                    [point.x, point.y, point.z],
                    [vel.x, vel.y, vel.z],
                );
            }
        }
    }
    fn on_crash_burst(&mut self, point: Vec3, vel: Vec3, dir: Vec3, flags: i32, size: f32) {
        if point.x.is_finite() && point.y.is_finite() && point.z.is_finite() {
            self.ui_events.push_crash_burst(CrashBurstVisualEvent {
                point,
                vel,
                dir,
                flags,
                size,
            });
        }
    }
    fn wheel_spray_enabled(&mut self) -> bool {
        true
    }
    fn on_wheel_spray(&mut self, pos: Vec3, dir: Vec3, span: f32, alt: bool) {
        if pos.x.is_finite() && pos.y.is_finite() && pos.z.is_finite() {
            self.ui_events.push_wheel_spray(WheelSprayVisualEvent {
                pos,
                dir,
                span,
                alt,
            });
        }
    }
    fn write_resource_entry(
        &mut self,
        resource_id: i32,
        _kind: i32,
        module_name: &str,
        data: &[u8],
        in_place: bool,
    ) {
        if in_place {
            if let Some(e) = self.resources.get_mut(resource_id) {
                e.data = data.to_vec();
            }
        } else {
            let row = (resource_id / 1000) as usize;
            let _ = self.resources.ensure_row(row);
            if self.resources.get(resource_id).is_none() {
                let _ = self.resources.create_entry(resource_id, module_name);
            }
            let _ = self
                .resources
                .set_data(resource_id, module_name, data.to_vec());
        }
    }
    fn rehome_resource_entry(
        &mut self,
        resource_id: i32,
        _old_module: &str,
        new_module: &str,
        _kind: i32,
        data: &[u8],
    ) {
        let row = (resource_id / 1000) as usize;
        let _ = self.resources.ensure_row(row);
        if self.resources.get(resource_id).is_none() {
            let _ = self.resources.create_entry(resource_id, new_module);
        }
        let _ = self
            .resources
            .set_data(resource_id, new_module, data.to_vec());
    }
}

impl AiDriverHost for NativeHostEnv {
    fn on_speed_fine(&mut self, limit: i32, speed: i32) {
        self.last_fine_limit = limit;
        self.last_fine_speed = speed;
    }
    fn play_vehicle_bump_sound(
        &mut self,
        _vehicle: crate::ai_driver::AiVehicleId,
        horn_kind: i32,
        rel_pos: Vec3,
    ) {
        if rel_pos.x.is_finite() && rel_pos.y.is_finite() && rel_pos.z.is_finite() {
            self.ui_events
                .push_ai_horn(AiBumpHornEvent { horn_kind, rel_pos });
        }
    }
    fn query_sharp_spheres(
        &mut self,
        room: HostNodeHandle,
        center: Vec3,
        radius: f32,
    ) -> Vec<Vec3> {
        let mut out = Vec::new();
        for grp in self.scene.query_sharp_points(room, center, radius) {
            if grp.is_sphere {
                for p in grp.local_points {
                    out.push(p.transform_point(&grp.node_world_mat));
                }
            }
        }
        out
    }
    fn find_room_name_along(
        &mut self,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
    ) -> Option<String> {
        let next = self.scene.query_room_transition(room, from, to)?;
        self.scene.node_name(next)
    }
    fn tsc_now_ms(&self) -> f64 {
        self.clock.tsc_now_ms()
    }
    fn timer_now(&self) -> f64 {
        self.clock.tsc_now_ms()
    }
    fn set_vehicle_in_mode(&mut self, core: &mut TruckCore, vehicle: AiVehicleId, mode: i32) {
        if let Ok(car_id) = TruckCarId::try_from(vehicle) {
            core.vehicles.car_set_in_mode(
                car_id,
                mode,
                &mut core.fleet,
                &mut core.cabs,
                &core.catalog,
                &core.startup,
                self,
            );
        }
    }
    fn step_vehicle_body(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        vehicle: AiVehicleId,
    ) -> bool {
        let Ok(car_id) = TruckCarId::try_from(vehicle) else {
            return false;
        };
        let player_car = core.player_view.validated_player_car(&core.vehicles);
        let mut ai_host = SplitNativeAiHost::snapshot(core, self);
        let ok = core.car_body_step_with_driver(car_id, player_car, ai, &mut ai_host, self);
        let deferred = std::mem::take(&mut ai_host.deferred);
        self.flush_deferred_ai(core, ai, deferred);
        ok
    }
    fn on_radio_command(&mut self, core: &mut TruckCore, ai: &mut AiWorld, cmd: i32) {
        TruckHost::on_radio_command(self, core, ai, cmd);
    }
    fn bullet_fly(
        &mut self,
        core: &mut TruckCore,
        ai: &mut AiWorld,
        room: HostNodeHandle,
        from: Vec3,
        to: Vec3,
        skip_body: MoverId,
        power: f32,
    ) {
        self.handle_bullet_fly(core, ai, room, from, to, Some(skip_body), power);
    }
    fn query_world_events(
        &mut self,
        room: HostNodeHandle,
        pos: Vec3,
    ) -> (Option<i32>, Vec<WorldEventItem>) {
        (
            self.traffic_light_state,
            self.scene.query_world_events(room, pos),
        )
    }
}
