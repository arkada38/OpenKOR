use std::sync::Arc;

use openkor_math::Vec3;
use openkor_ui::{
    ActiveOrderHud, CarListRow, ContextPanelSnapshot, DevCatalogRow, DevProjectedLabel,
    DevProjectedLine, DevScenarioBanner, EconomyDialog, ExchangeDriverRow, ExchangeScreenSnapshot,
    GasStationSnapshot, HudLightsData, HudSnapshot, MapMode, MapObstacle, MapPresentKind,
    MapPresentMarker, MapRoadSegment, MapServiceKind, MapServiceNode, MapTownMarker,
    MapVehicleMarker, ProfilerHudMode, PromptKeyBindings, ReplayHudSnapshot, ScoreRow,
    ServiceScreenSnapshot, TownBoardRow, UiColor, bind_key_hints,
};
use openkor_world::ui_hooks::{UiContextPanelData, UiExchangeScreenData};

use super::super::config::extract_camera_yaw;
use super::super::cutscenes::BUILTIN_CUTSCENES;
use super::super::input_ffb::format_f1_binding_label;
use super::super::renderer::{
    project_world_segment_clipped, project_world_to_screen, retail_top_mirror_rects,
};
use super::LiveGameSession;

impl LiveGameSession {
    pub(in crate::live_game) fn rebuild_map_cache(&mut self) {
        let mut roads = Vec::new();
        let mut towns = Vec::new();
        let mut services = Vec::new();
        let mut min_x = f32::INFINITY;
        let mut min_ny = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_ny = f32::NEG_INFINITY;

        // Retail `Map_BuildRoads` (`game_shell.cpp:10273-10348`):
        // 1. Compute full-world `(x, -y)` bounds across ALL roads first so discovering hidden
        //    roads never shifts map scale or centering.
        for edge in &self.host.world.ai.road_net.edges {
            for obj in &edge.objects {
                let seg_count = obj.shape.segment_count().max(0);
                for seg in 0..seg_count {
                    for &t in &[0.0_f64, 1.0_f64] {
                        let p = obj.shape.point_at(t, seg);
                        let (px, py) = (p.x as f32, p.y as f32);
                        if px.is_finite() && py.is_finite() {
                            min_x = min_x.min(px);
                            min_ny = min_ny.min(-py);
                            max_x = max_x.max(px);
                            max_ny = max_ny.max(-py);
                        }
                    }
                }
            }
        }
        // 2. Subdivide visible roads at retail step `|maxY - minY| * 0.0025` (~35 m).
        //    Match retail `Map_BuildRoads` , which tests bit `0x20`
        //    once per edge on `objects[0]` (`GetRoadParameters(GetRoadPosition(edge))`).
        let map_step = if min_ny.is_finite() && max_ny.is_finite() {
            ((max_ny - min_ny).abs() * 0.0025).clamp(15.0, 50.0)
        } else {
            35.0
        };
        let reveal_all = self.host.env.ui_events.map_reveal;
        for edge in &self.host.world.ai.road_net.edges {
            let discovered = reveal_all || (edge.flags & 0x200) != 0;
            let edge_hidden = edge
                .objects
                .first()
                .is_some_and(|obj| (obj.flags & 0x20) != 0);
            if edge_hidden && !discovered {
                continue;
            }
            for obj in &edge.objects {
                let seg_count = obj.shape.segment_count().max(0);
                let is_curve = matches!(obj.shape, openkor_road::RoadObjectShape::Curves { .. });
                for seg in 0..seg_count {
                    let p0 = obj.shape.point_at(0.0, seg);
                    let p1 = obj.shape.point_at(1.0, seg);
                    let dx = (p1.x - p0.x) as f32;
                    let dy = (p1.y - p0.y) as f32;
                    let seg_len = (dx * dx + dy * dy).sqrt();
                    let min_steps = if is_curve { 2 } else { 1 };
                    let steps_per_seg: i32 =
                        ((seg_len / map_step).ceil() as i32).clamp(min_steps, 32);
                    for st in 0..steps_per_seg {
                        let t0 = f64::from(st) / f64::from(steps_per_seg);
                        let t1 = f64::from(st + 1) / f64::from(steps_per_seg);
                        let a = obj.shape.point_at(t0, seg);
                        let b = obj.shape.point_at(t1, seg);
                        let (ax, ay) = (a.x as f32, a.y as f32);
                        let (bx, by) = (b.x as f32, b.y as f32);
                        if ax.is_finite() && ay.is_finite() && bx.is_finite() && by.is_finite() {
                            roads.push(MapRoadSegment {
                                x0: ax,
                                y0: ay,
                                x1: bx,
                                y1: by,
                            });
                        }
                    }
                }
            }
        }
        for tid in 0..self.host.world.ai.town_count() {
            let name = self.host.world.ai.town_title(tid).unwrap_or("").to_owned();
            let flags = self.host.world.ai.town_flags(tid);
            let pos = self
                .host
                .world
                .with_ai(&mut self.host.env, |ai, ah| ai.town_coordinates(tid, ah));
            if pos[0].is_finite() && pos[1].is_finite() {
                towns.push(MapTownMarker {
                    index: tid,
                    name,
                    x: pos[0],
                    y: pos[1],
                    flags,
                });
            }
        }
        let node_count = self.host.world.ai.road_net.node_count();
        for nid in 0..node_count {
            let nid_i32 = nid as i32;
            if (self.host.world.ai.node_flags(nid_i32) & 8) == 0 {
                continue;
            }
            let Some(name) = self.host.world.ai.node_name(nid_i32) else {
                continue;
            };
            let kind = if name.starts_with("mapSto") {
                Some(MapServiceKind::Repair)
            } else if name.starts_with("mapPark") {
                Some(MapServiceKind::Parking)
            } else {
                None
            };
            if let Some(kind) = kind {
                let pos = self.host.world.ai.node_position_f32(nid_i32);
                if pos[0].is_finite() && pos[1].is_finite() {
                    services.push(MapServiceNode {
                        x: pos[0],
                        y: pos[1],
                        kind,
                    });
                }
            }
        }
        self.cached_map_roads = Arc::from(roads);
        self.cached_map_towns = Arc::from(towns);
        self.cached_map_services = Arc::from(services);
        if min_x.is_finite() && max_x > min_x && max_ny > min_ny {
            self.cached_map_bounds = [min_x, min_ny, max_x, max_ny];
        } else {
            self.cached_map_bounds = [-1000.0, -1000.0, 1000.0, 1000.0];
        }
        // Populate built-in showcase cutscenes & benchmark tours first (Deviation DEV-045),
        // followed by any `.scn` test scenarios discovered via VFS (`tests/scenarios`).
        let mut scns: Vec<String> = BUILTIN_CUTSCENES
            .iter()
            .map(|c| c.title.to_owned())
            .collect();
        if let Ok(entries) = self.host.env.vfs.list_dir("tests/scenarios") {
            let mut file_scns: Vec<String> = entries
                .into_iter()
                .filter_map(|e| {
                    e.name
                        .ends_with(".scn")
                        .then(|| format!("tests/scenarios/{}", e.name))
                })
                .collect();
            file_scns.sort();
            scns.extend(file_scns);
        }
        self.cached_scenarios = Arc::from(scns);
        // Populate `dev_menu` Tab 1 vehicle & semitrailer catalogs from `TruckWorld`.
        let dm_cat = self.host.ui_dm_catalog();
        self.cached_dm_vehicles = dm_cat
            .vehicles
            .into_iter()
            .enumerate()
            .map(|(index, v)| DevCatalogRow {
                index,
                category: v.category,
                grp: v.grp,
                tech_name: v.tech_name,
                display_name: v.display_name,
                skin_subs: v.skin_subs,
            })
            .collect::<Vec<_>>()
            .into();
        self.cached_dm_trailers = dm_cat
            .trailers
            .into_iter()
            .enumerate()
            .map(|(index, t)| DevCatalogRow {
                index,
                category: t.category,
                grp: t.grp,
                tech_name: t.tech_name,
                display_name: t.display_name,
                skin_subs: t.skin_subs,
            })
            .collect::<Vec<_>>()
            .into();
    }

    /// Builds a strictly read-only [`HudSnapshot`] from the current world state (Oracle-invariant).
    #[must_use]
    pub fn build_hud_snapshot(&self) -> HudSnapshot {
        let (vw, vh) = self.viewport_size;
        let world_ready = self.is_world_ready();
        let in_cab_view = self.host.world.core.player_view.camera_mode_1400 == 0;
        let override_cam_active = self.has_override_cam();
        let mirror_frame_rect = if world_ready
            && self
                .renderer
                .should_show_top_mirror(!override_cam_active && in_cab_view)
            && vw >= 160
            && vh >= 120
        {
            self.renderer
                .last_top_mirror_rect
                .or_else(|| Some(retail_top_mirror_rects(vw, vh, self.ui.options.top_hud).0))
        } else {
            None
        };
        let side_mirrors = if world_ready && !override_cam_active && in_cab_view {
            self.renderer.last_side_mirrors.clone()
        } else {
            Vec::new()
        };

        let kb = &self.host.env.input.bindings;
        let prompt_key_bindings = PromptKeyBindings {
            buy: (kb.primary_keys[33], kb.secondary_keys[33]),
            sell: (kb.primary_keys[34], kb.secondary_keys[34]),
            start_engine: (kb.primary_keys[41], kb.secondary_keys[41]),
        };

        let mut snap = HudSnapshot {
            world_loaded: world_ready,
            paused: self.paused,
            driver_name: self.config.driver_name.clone(),
            hour: self.host.world.core.weather.active_hour(),
            game_time_secs: self.host.env.clock.game_time,
            frame_counter: self.sim_frame_count,
            weather_zone: self.host.world.core.weather.zone_index(),
            raining: !self.host.world.core.weather.active_stillness().is_nan()
                && self.host.world.core.weather.active_stillness() > 0.08,
            camera_chase: !in_cab_view,
            free_cam_active: override_cam_active,
            fps: self.last_fps,
            pager: self.pager_state.clone(),
            mirror_frame_rect,
            side_mirrors,
            prompt_key_bindings,
            map_bounds: self.cached_map_bounds,
            map_roads: Arc::clone(&self.cached_map_roads),
            map_towns: Arc::clone(&self.cached_map_towns),
            map_service_nodes: Arc::clone(&self.cached_map_services),
            scenario_files: Arc::clone(&self.cached_scenarios),
            map_line_width_pct: self.ui.options.openkor.map_line_width_pct,
            map_icon_scale_pct: self.ui.options.openkor.map_icon_scale_pct,
            photo_mode_active: self.photo_mode.active,
            cutscene_active: self.active_cutscene.is_some(),
            photo_mode: self.photo_mode.build_overlay(),
            active_achievement_toast: self
                .achievements
                .active_toast_view(self.ui.mess.is_russian()),
            ..HudSnapshot::default()
        };

        if self.ui.dev_menu.open
            || self.ui.dev_menu.effective_profiler_hud() != ProfilerHudMode::Off
        {
            snap.frame_profile = self.profiler.snapshot();
        }
        if self.ui.dev_menu.open {
            snap.pass_timings = self.renderer.last_pass_timings.clone();
        }

        if !self.is_world_ready() {
            return snap;
        }

        if let Some(pcar) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
        {
            let dash = self.host.world.core.vehicles.dash_snapshot(
                pcar,
                &self.host.world.core.fleet,
                &self.host.world.core.cabs,
            );
            let hl = self
                .host
                .world
                .core
                .vehicles
                .hud_lights_snapshot(pcar, &self.host.world.core.cabs);
            let sum_abs9 = self
                .host
                .world
                .core
                .vehicles
                .car_sum_abs9(pcar, &self.host.world.core.fleet);
            let has_input = self
                .host
                .world
                .core
                .vehicles
                .car_has_input(pcar, &self.host.world.core.fleet);

            snap.speed_mps = Vec3::new(dash.vel[0], dash.vel[1], dash.vel[2]).length() as f32;
            snap.speed_kmh = snap.speed_mps * 3.6;
            snap.rpm_20968 = dash.rpm_20968;
            snap.gear = dash.gear_20996;
            snap.auto_gearbox = dash.auto_21024 != 0;
            snap.diff_lock_flag = dash.i21020;
            snap.diff_lock = dash.i21020 != 0;
            snap.fuel_norm = dash.fuel_20988.clamp(0.0, 1.0);
            snap.wear_norm = dash.wear_20992.clamp(0.0, 1.0);

            let is_passenger_car = hl.has_cab
                && self.host.world.core.catalog.types.category_of(hl.cab_type) == Some(0);
            snap.lights = HudLightsData {
                cab_type: hl.cab_type,
                is_passenger_car,
                flags_15508: hl.flags_15508,
                i15504: hl.i15504,
                i15512: hl.i15512,
                f15552: hl.f15552,
                ramp_16060: hl.ramp_16060,
                ramp_16164: hl.ramp_16164,
                ramp_16216: hl.ramp_16216,
                sum_abs9,
                has_input,
                ai_lights: [0; 19],
            };

            if let Some(v) = self.host.world.core.vehicles.get(pcar) {
                snap.headlights_on = v.sync.flags_20920 != 0;
                snap.engine_state = v.engine_state_21012;
                snap.wipers_on = self.windscreen.wipers_off == 0;
                snap.handbrake_on = self.host.env.input.action_pressed(22) != 0;
                snap.trailer_hitched = v.hitch_partner.is_some();
                snap.trailer_state = if snap.trailer_hitched {
                    1
                } else if self.trailer_hud_state == 2 {
                    2
                } else {
                    0
                };
                if let Some(rec) = usize::try_from(v.car_type)
                    .ok()
                    .and_then(|i| self.host.world.core.catalog.types.get(i))
                {
                    let redline = rec.gauge_params_2056[2].max(1.0);
                    snap.rpm_norm = (v.rpm2_20972 / redline).clamp(0.0, 1.0);
                    if !rec.type_name.is_empty() {
                        snap.vehicle_name = rec.type_name.clone();
                    }
                }
                if let Some(body) = self.host.world.core.fleet.get(v.body) {
                    let m = body.active_matrix();
                    snap.player_pos = [m.m[9], m.m[10], m.m[11]];
                    snap.player_forward = [m.m[3], m.m[4], m.m[5]];
                    snap.player_yaw = extract_camera_yaw(Vec3::new(m.m[3], m.m[4], m.m[5]));
                }
                if v.kind == openkor_world::vehicle::VehicleKind::Tractor
                    && v.hitch_partner.is_none()
                {
                    let ppos = snap.player_pos;
                    snap.nearby_trailer_attachable =
                        self.host.world.core.vehicles.iter_active().any(|tid| {
                            if tid == pcar {
                                return false;
                            }
                            let Some(tl) = self.host.world.core.vehicles.get(tid) else {
                                return false;
                            };
                            if tl.kind != openkor_world::vehicle::VehicleKind::Trailer
                                || tl.hitch_partner.is_some()
                            {
                                return false;
                            }
                            let near = self.host.world.core.fleet.get(tl.body).is_some_and(|tb| {
                                let tm = tb.active_matrix();
                                let dx = tm.m[9] - ppos[0];
                                let dy = tm.m[10] - ppos[1];
                                let dz = tm.m[11] - ppos[2];
                                dx * dx + dy * dy + dz * dz <= 22.0 * 22.0
                            });
                            near || self.host.world.core.vehicles.trailer_hitch_check(
                                pcar,
                                tid,
                                &self.host.world.core.fleet,
                                &self.host.world.core.catalog,
                            ) == 0
                        });
                }
            }
            let ws = self.host.world.vehicle_water_snapshot(pcar);
            snap.wrecked = ws.dead_flag != 0 || ws.in_water_flag != 0;
        }

        // Nearest town name from cached markers
        let mut best_dist = f32::INFINITY;
        for t in self.cached_map_towns.iter() {
            if (t.flags & 3) != 0 {
                continue;
            }
            let d = (t.x - snap.player_pos[0]).hypot(t.y - snap.player_pos[1]);
            if d < best_dist {
                best_dist = d;
                snap.nearby_town = t.name.clone();
            }
        }

        // Strictly read-only AI telemetry extraction
        let ai = &self.host.world.ai;
        let now_ai = ai.globals.last_event_time;
        let pcar_health = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
            .map_or(1.0, |cid| {
                self.host.world.core.vehicles.car_health_555500(
                    cid,
                    &self.host.world.core.fleet,
                    &self.host.world.core.cabs,
                )
            });

        if let Some(pl) = ai.players.values().find(|p| p.kind == 1) {
            let pid = pl.id;
            snap.virtual_capital = ai.get_player_virtual_capital(pid) as i32;
            snap.capital = pl.money as i32;
            snap.player_value = pl.money;
            snap.player_cargo_value = ai.player_cargo_value(pid);
            snap.cargo_value = snap.player_cargo_value as i32;
            snap.player_profit =
                openkor_ai::drivers::player_profit(snap.player_cargo_value, pcar_health);
            snap.profit = snap.player_profit as i32;
            snap.licences = ai.player_licence_count(pid);
            if let Some(&earliest_exp) = pl.licences.first() {
                snap.licence_time_secs = (earliest_exp - now_ai).max(0.0);
            }

            // Localized retail vehicle name (`pd->pb20`) + load capacities (`Player_AllCosts`)
            snap.player_is_female = usize::try_from(pl.place_id)
                .ok()
                .and_then(|i| ai.names.get(i))
                .is_some_and(|n| n.sex == openkor_ai::world::types::DriverSex::Female);
            let mut max_weight = 0.0_f64;
            let mut max_volume = 0.0_f64;
            if let Some(drv) = &pl.primary_vehicle
                && drv.vehicle_descr_idx >= 0
                && let Some(vd) = ai.vehicles.get(drv.vehicle_descr_idx as usize)
            {
                if !vd.display_name.is_empty() {
                    snap.vehicle_name = vd.display_name.clone();
                }
                if let Some(rec) = usize::try_from(vd.tech_type_idx)
                    .ok()
                    .and_then(|i| self.host.world.core.catalog.types.get(i))
                {
                    if vd.class != openkor_ai::world::types::VehicleClass::Semitrailer {
                        max_weight += f64::from(rec.base_cost);
                    }
                    if vd.class != openkor_ai::world::types::VehicleClass::Tractor {
                        max_volume += f64::from(rec.price_per_cap) * f64::from(rec.capacity);
                    }
                }
            }
            if let Some(trl) = &pl.trailer_vehicle
                && trl.vehicle_descr_idx >= 0
                && let Some(vd) = ai.vehicles.get(trl.vehicle_descr_idx as usize)
                && vd.class != openkor_ai::world::types::VehicleClass::Tractor
                && let Some(rec) = usize::try_from(vd.tech_type_idx)
                    .ok()
                    .and_then(|i| self.host.world.core.catalog.types.get(i))
            {
                max_volume += f64::from(rec.price_per_cap) * f64::from(rec.capacity);
            }

            let carried_orders: Vec<&openkor_ai::world::types::PlayerOrder> = pl
                .primary_vehicle
                .iter()
                .chain(pl.trailer_vehicle.iter())
                .flat_map(|dv| dv.orders.iter())
                .collect();
            let has_orders = !carried_orders.is_empty();
            let has_active_job =
                !ai.listed_players.is_empty() || pl.state == 5 || has_orders || pl.listed_flag != 0;
            let (rpos, rtot) = ai.player_race_standing(pid);
            if has_active_job {
                snap.race_standing = rpos + 1;
                snap.race_total = rtot + 1;
            } else {
                snap.race_standing = -1;
                snap.race_total = 0;
            }

            // Navigator turn arrow requires `PLAYER_FLAG_HAS_CARGO_OR_ROUTE` (`0x2000`, `helicopter.cpp:5573`)
            snap.turn_signal = if (pl.flags & 0x2000) != 0 {
                ai.player_turn_signal(pid)
            } else {
                0
            };
            if let Some(slots) = ai.player_get_state(pid) {
                for (dst, src) in snap.lights.ai_lights.iter_mut().zip(slots.iter()) {
                    *dst = src.dw0 as i32;
                }
            }
            let law = ai.player_law(pid);
            snap.police_law_flags = (law.cglt0.i8 as u32) | ((law.cglt1.i8 as u32) << 16);

            // Sum weight/volume bars across ALL carried orders (`Hud_DrawOverlays:2067-2074`)
            const LOAD_SCALE: f64 = 76.0;
            let mut load_mass_acc = 0.0_f64;
            let mut load_vol_acc = 0.0_f64;
            for ord in &carried_orders {
                if let Some(m) = ai.merchandise.get(ord.cargo_id as usize) {
                    if max_weight > 0.0 {
                        load_mass_acc += m.weight_per_unit * ord.quantity * LOAD_SCALE / max_weight;
                    }
                    if max_volume > 0.0 {
                        load_vol_acc += m.volume_per_unit * ord.quantity * LOAD_SCALE / max_volume;
                    }
                }
                if let Ok(ti) = usize::try_from(ord.dest_town)
                    && !snap.active_order_dest_towns.contains(&ti)
                    && snap.active_order_dest_towns.len() < 2
                {
                    snap.active_order_dest_towns.push(ti);
                }
            }

            if let Some(&first_ord) = carried_orders.first() {
                snap.remaining_time_secs = (first_ord.deadline - now_ai).max(0.0);
                let merch = ai.merchandise.get(first_ord.cargo_id as usize);
                let merch_max_price = merch.map_or(0.0, |m| m.max_price);
                let mut cargo_name = merch.map(|m| m.display_name.clone()).unwrap_or_default();
                if first_ord.slot_b >= 0
                    && let Some(dm) = ai.merchandise.get(first_ord.slot_b as usize)
                {
                    cargo_name = dm.display_name.clone();
                }
                let illegal_name = if first_ord.slot_a >= 0 {
                    snap.has_illegal_order = true;
                    ai.merchandise
                        .get(first_ord.slot_a as usize)
                        .map(|m| m.display_name.clone())
                } else {
                    None
                };
                let dest_town_idx = usize::try_from(first_ord.dest_town).ok();
                let dest_title = dest_town_idx
                    .and_then(|ti| ai.towns.get(ti))
                    .map(|t| t.title.clone())
                    .unwrap_or_default();
                let bonus_factor =
                    openkor_ai::orders::OrderPricingConfig::RETAIL_DEFAULTS.bonus_factor;
                let full_pay = openkor_ai::orders::order_pay(
                    first_ord.price,
                    first_ord.order_kind,
                    0.0,
                    first_ord.order_kind == openkor_ai::orders::ORDER_KIND_STANDARD,
                    bonus_factor,
                );
                let ord_rec = openkor_ai::orders::OrderRecord {
                    cargo_id: openkor_ai::ids::CargoId::from_raw(first_ord.cargo_id),
                    slot_a: first_ord.slot_a,
                    slot_b: first_ord.slot_b,
                    dest_town: openkor_ai::ids::TownId::from_raw(first_ord.dest_town),
                    src_town: openkor_ai::ids::TownId::from_raw(first_ord.src_town),
                    pos: first_ord.pos,
                    quantity: first_ord.quantity,
                    price: first_ord.price,
                    deadline: first_ord.deadline,
                    created: first_ord.created,
                    route_duration: first_ord.route_duration,
                    remaining_fraction: first_ord.remaining_fraction,
                    order_kind: first_ord.order_kind,
                    route_cost: first_ord.route_cost,
                    i136: first_ord.seen_flag,
                };
                let bonus = first_ord.order_kind == openkor_ai::orders::ORDER_KIND_STANDARD;
                let remaining_pay = openkor_ai::orders::order_margin(
                    &ord_rec,
                    merch_max_price,
                    f64::from(pl.dw520 as i32),
                    bonus,
                    bonus_factor,
                    |_| {},
                )
                .margin;
                snap.cargo_summary = cargo_name.clone();
                snap.active_order = Some(ActiveOrderHud {
                    cargo_name,
                    illegal_name,
                    destination: dest_title,
                    dest_town_idx,
                    full_pay,
                    remaining_pay,
                    load_mass_px: (load_mass_acc as i32).clamp(0, 76),
                    load_vol_px: (load_vol_acc as i32).clamp(0, 76),
                });
            } else if pl.state == 5 || ai.globals.scenario == 1 || ai.globals.scenario == 2 {
                // Retail race countdown fallback (`RACE_DAY_LENGTH = 1800.0`, `economy.rs:3048-3054`)
                let elapsed = if (pl.flags & 0x4000) != 0 && (pl.flags & 0x100) == 0 {
                    now_ai - pl.d784
                } else {
                    pl.d800
                };
                snap.remaining_time_secs = (1800.0 - elapsed).max(0.0);
            }

            if snap.vehicle_name.is_empty() {
                snap.vehicle_name = pl.display_name.as_deref().unwrap_or(&pl.name).to_owned();
            }
        }

        // F2 CarList rows (`CarList_Draw`, `helicopter.cpp:885-939`, read-only):
        // populated lazily only when F2 CarList or EndGame is visible.
        if self.ui.hud.show_f2_cars
            || matches!(self.ui.economy, Some(EconomyDialog::EndGame { .. }))
        {
            let mut car_rows: Vec<(f64, bool, CarListRow)> = Vec::new();
            let mut player_row: Option<CarListRow> = None;
            for p in ai.players.values() {
                if (p.kind == 1 || p.kind == 2) && (p.flags & 0x800) == 0 {
                    let row = CarListRow {
                        name: p.display_name.as_deref().unwrap_or(&p.name).to_owned(),
                        progress_pct: (p.rating * 100.0) as i32,
                        licences: p.hired_drivers.len() as i32,
                        distance_km: p.team_cost as f32,
                        icon_idx: if (p.flags & 0x1000) != 0 && p.logo_idx >= 0 {
                            Some(p.logo_idx as usize)
                        } else {
                            None
                        },
                        is_player: p.kind == 1,
                    };
                    if p.kind == 1 {
                        player_row = Some(row.clone());
                    }
                    car_rows.push((p.rating, p.kind == 1, row));
                }
            }
            car_rows.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.name.cmp(&b.2.name))
            });
            let mut listed: Vec<CarListRow> = Vec::with_capacity(10);
            let mut player_included = false;
            for (_, is_pl, row) in car_rows.into_iter().take(10) {
                if listed.len() == 9 && !player_included && !is_pl {
                    break;
                }
                if is_pl {
                    player_included = true;
                }
                listed.push(row);
            }
            if !player_included && let Some(pr) = player_row {
                listed.push(pr);
            }
            snap.car_list = listed;
        }

        // Dynamic map overlays (presents, obstacles, other vehicles) populated lazily only while
        // the minimap or full map is visible.
        if self.ui.hud.map_mode != MapMode::Off {
            let reveal_presents = self.host.env.ui_events.map_reveal;
            for pr in ai.presents.values() {
                let fl = pr.state_flags;
                let kind = if (fl & 64) != 0 && (fl & 32) != 0 {
                    MapPresentKind::Trailer
                } else if (fl & 64) != 0 && reveal_presents {
                    MapPresentKind::Box
                } else if (fl & 64) == 0 && (fl & 16) != 0 && reveal_presents {
                    MapPresentKind::Tank
                } else {
                    continue;
                };
                let (px, py) = if pr.node_id >= 0
                    && let Some(rn) = ai.road_net.nodes.get(pr.node_id as usize)
                    && (rn.flags & 128) != 0
                    && let Some(meta) = ai.node_meta.get(pr.node_id as usize)
                {
                    (meta.mat[9] as f32, meta.mat[10] as f32)
                } else {
                    (pr.pos.x as f32, pr.pos.y as f32)
                };
                if px.is_finite() && py.is_finite() {
                    snap.map_presents
                        .push(MapPresentMarker { x: px, y: py, kind });
                }
            }

            // Active obstacles (`Map_Draw`, `game_shell.cpp:10634-10644`, read-only)
            for ob in &ai.obstacles {
                if ob.switch.value {
                    snap.map_obstacles.push(MapObstacle {
                        x: ob.pos.x as f32,
                        y: ob.pos.y as f32,
                    });
                }
            }

            // Other vehicles on the map (`I_tr_myc.msk` / `I_tr_opp.msk`, using `live_pos()`, read-only)
            for p in ai.players.values() {
                if p.kind == 1 {
                    continue;
                }
                let is_owned = p.boss.id.is_some();
                if !is_owned && (p.flags & 128) == 0 {
                    continue;
                }
                let pos = p.live_pos();
                if pos.x.is_finite() && pos.y.is_finite() {
                    snap.map_vehicles.push(MapVehicleMarker {
                        x: pos.x as f32,
                        y: pos.y as f32,
                        is_owned,
                        label: p.display_name.as_deref().unwrap_or(&p.name).to_owned(),
                    });
                }
            }
        }

        let gas = self.host.ui_gas_station_info();
        snap.gas_station = GasStationSnapshot {
            fuel_liters: gas.fuel_liters,
            tank_cap: gas.tank_cap,
            price_per_liter: gas.price_per_liter,
            cash: gas.cash,
            in_gas_zone: gas.in_gas_zone,
            stopped: gas.stopped,
        };
        let svc = self.host.ui_query_service_screen();
        snap.service_screen = ServiceScreenSnapshot {
            vehicle_name: svc.vehicle_name,
            cash: svc.cash,
            in_service_zone: svc.in_service_zone,
            stopped: svc.stopped,
            upgrade_available: svc.upgrade_available,
            upgrade_installed: svc.upgrade_installed,
            upgrade_prices: svc.upgrade_prices,
            repair_prices: svc.repair_prices,
            used_car_surcharge: svc.used_car_surcharge,
            has_used_car_flag: svc.has_used_car_flag,
        };
        snap.context_panel = self.cached_context_panel.clone();
        snap.active_notice_card = self.active_notice_card.as_ref().map(|(c, _)| c.clone());
        snap.active_screen_notice = self.active_screen_notice.as_ref().map(|(m, _)| m.clone());
        // Retail `Game_Frame` (`world_objects.cpp:4333-4338`): when no higher-priority notice is
        // visible and the player's engine is stopped (`engine_on_10100 == 0`), show `mess[118]`.
        if snap.active_screen_notice.is_none()
            && self.world_loaded
            && !self.ui.is_front_end()
            && let Some(pcar) = self
                .host
                .world
                .core
                .player_view
                .validated_player_car(&self.host.world.core.vehicles)
            && let Some(cab_id) = self.host.world.core.vehicles.get(pcar).and_then(|v| v.cab)
            && let Some(cab) = self.host.world.core.cabs.get(cab_id)
            && cab.engine.engine_on_10100 == 0
        {
            let m118 = self.ui.mess.get_utf8(118);
            let raw_prompt = if m118.is_empty() {
                "Нажмите <пробел> для зажигания"
            } else {
                m118
            };
            // Deviation DEV-017: rewrite hardcoded ignition key token from live bindings.
            snap.active_screen_notice =
                Some(bind_key_hints(raw_prompt, snap.prompt_key_bindings).into_owned());
        }
        if matches!(self.ui.economy, Some(EconomyDialog::Exchange { .. })) {
            snap.exchange = self.cached_exchange.clone();
        }
        snap.cb_targets = self.cached_cb_targets.clone();
        snap.cb_vehicle_order = self.cached_cb_order.clone();
        snap.player_photo_idx = self.ui.options.driver_photo;
        snap.arcade_mode = self.ui.options.sp.arcade;
        snap.fuel_liters = gas.fuel_liters;
        snap.tank_cap = gas.tank_cap;
        snap.trailer_name = self.host.ui_player_trailer_name();
        if let Some(pcar) = self
            .host
            .world
            .core
            .player_view
            .validated_player_car(&self.host.world.core.vehicles)
            && let Some(v) = self.host.world.core.vehicles.get(pcar)
        {
            snap.player_grp = v.car_type;
            snap.player_res_id = v.resource_id;
        }
        snap.current_module_room = self
            .host
            .env
            .scene
            .node_name(self.host.env.scene.camera_room)
            .unwrap_or_else(|| "world".to_owned());
        snap.weather_intensity_pct = (self
            .host
            .world
            .core
            .weather
            .state
            .wave_value(0.0)
            .clamp(0.0, 1.0)
            * 100.0) as f32;
        snap.free_cam_speed = self.free_cam.speed;
        snap.draw_calls_3d = self.renderer.last_draw_calls;
        snap.lit_draw_calls_3d = self.renderer.last_draw_calls;
        snap.active_lights_count = self.renderer.last_active_lights_count;
        snap.dev_vehicles = Arc::clone(&self.cached_dm_vehicles);
        snap.dev_trailers = Arc::clone(&self.cached_dm_trailers);
        if self.ui.dev_menu.open {
            snap.dev_light_inspector = self.renderer.last_lights.clone();
            snap.dev_cluster_stats = self.renderer.last_cluster_stats;
        }

        if !self.benchmark_clean_overlays
            && let Some((view_4x4, proj_4x4)) = self.renderer.last_main_view_proj
        {
            let (vw, vh) = (self.viewport_size.0 as f32, self.viewport_size.1 as f32);
            let push_seg =
                |lines: &mut Vec<DevProjectedLine>, a: [f32; 3], b: [f32; 3], color: UiColor| {
                    if let Some((x0, y0, x1, y1)) =
                        project_world_segment_clipped(&view_4x4, &proj_4x4, a, b, vw, vh)
                    {
                        lines.push(DevProjectedLine {
                            x0,
                            y0,
                            x1,
                            y1,
                            color,
                        });
                    }
                };
            let push_box_corners =
                |lines: &mut Vec<DevProjectedLine>, c: &[[f32; 3]; 8], color: UiColor| {
                    const EDGES: [(usize, usize); 12] = [
                        (0, 1),
                        (1, 2),
                        (2, 3),
                        (3, 0),
                        (4, 5),
                        (5, 6),
                        (6, 7),
                        (7, 4),
                        (0, 4),
                        (1, 5),
                        (2, 6),
                        (3, 7),
                    ];
                    for &(i, j) in &EDGES {
                        push_seg(lines, c[i], c[j], color);
                    }
                };

            if self.ui.dev_menu.world_traffic {
                for tr in self.host.ui_active_traffic_debug() {
                    let roof_pos = [tr.pos[0], tr.pos[1], tr.pos[2] + 2.8];
                    if let Some((sx, sy)) =
                        project_world_to_screen(&view_4x4, &proj_4x4, roof_pos, vw, vh)
                    {
                        let tag_state = if tr.is_reverse {
                            " [ЗАДН.ХОД!]"
                        } else if tr.is_stopped {
                            " [СТОИТ]"
                        } else if tr.on_rails {
                            " [РЕЛЬСЫ]"
                        } else {
                            ""
                        };
                        let color = if tr.is_reverse {
                            UiColor::RED
                        } else if tr.is_stopped {
                            UiColor::RETAIL_YELLOW
                        } else {
                            UiColor::GREEN
                        };
                        snap.dev_traffic_labels.push(DevProjectedLabel {
                            x: sx,
                            y: sy,
                            line1: format!(
                                "[{}] {} ({:.0}м)",
                                tr.role_tag, tr.model_name, tr.dist_m
                            ),
                            line2: format!(
                                "{:.0} км/ч{tag_state} | id:{}",
                                tr.speed_kmh, tr.resource_id
                            ),
                            color,
                            dot_only: false,
                        });
                    }
                }
            }
            if self.ui.dev_menu.world_lights {
                for l in &self.renderer.last_lights {
                    if l.kind == "DIR" {
                        continue;
                    }
                    if let Some((sx, sy)) =
                        project_world_to_screen(&view_4x4, &proj_4x4, l.pos_or_dir, vw, vh)
                    {
                        snap.dev_light_labels.push(DevProjectedLabel {
                            x: sx,
                            y: sy,
                            line1: format!("L#{} {} R:{:.0}", l.slot, l.origin, l.range),
                            line2: String::new(),
                            color: UiColor::RETAIL_YELLOW,
                            dot_only: false,
                        });
                    }
                }
            }

            // Selected light 3D wireframe volume (persists even after closing `F11`).
            if let Some(sel_slot) = self.ui.dev_menu.selected_light_slot
                && let Some(l) = self
                    .renderer
                    .last_lights
                    .iter()
                    .find(|r| r.slot == sel_slot)
            {
                let push_circle = |lines: &mut Vec<DevProjectedLine>,
                                   center: Vec3,
                                   u: Vec3,
                                   v: Vec3,
                                   radius: f32,
                                   segs: usize,
                                   color: UiColor| {
                    let mut prev = center + u * radius;
                    for s in 1..=segs {
                        let a = (s as f32 / segs as f32) * core::f32::consts::TAU;
                        let cur = center + u * (radius * a.cos()) + v * (radius * a.sin());
                        push_seg(
                            lines,
                            [prev.x, prev.y, prev.z],
                            [cur.x, cur.y, cur.z],
                            color,
                        );
                        prev = cur;
                    }
                };
                let basis = |dir: Vec3| -> (Vec3, Vec3) {
                    let helper = if dir.z.abs() < 0.9 {
                        Vec3::new(0.0, 0.0, 1.0)
                    } else {
                        Vec3::new(1.0, 0.0, 0.0)
                    };
                    let u = dir.cross(helper).normalized();
                    let v = dir.cross(u);
                    (u, v)
                };
                let col_main = UiColor::CYAN;
                let col_inner = UiColor::rgba(72, 160, 210, 220);
                if l.kind == "DIR" {
                    let cam_pos = self.player_truck_world_pos() + Vec3::new(0.0, 0.0, 5.0);
                    let dir = Vec3::new(l.direction[0], l.direction[1], l.direction[2]);
                    let dir_n = if dir.length_sq() > 1e-6 {
                        dir.normalized()
                    } else {
                        Vec3::new(0.0, 0.0, -1.0)
                    };
                    let (u, _) = basis(dir_n);
                    let from = cam_pos + Vec3::new(0.0, 0.0, 6.0);
                    let to = from + dir_n * 8.0;
                    push_seg(
                        &mut snap.dev_world_lines,
                        [from.x, from.y, from.z],
                        [to.x, to.y, to.z],
                        col_main,
                    );
                    let head_l = to - dir_n * 1.5 + u * 0.7;
                    let head_r = to - dir_n * 1.5 - u * 0.7;
                    push_seg(
                        &mut snap.dev_world_lines,
                        [to.x, to.y, to.z],
                        [head_l.x, head_l.y, head_l.z],
                        col_main,
                    );
                    push_seg(
                        &mut snap.dev_world_lines,
                        [to.x, to.y, to.z],
                        [head_r.x, head_r.y, head_r.z],
                        col_main,
                    );
                } else if l.kind == "SPOT" {
                    let apex = Vec3::new(l.pos_or_dir[0], l.pos_or_dir[1], l.pos_or_dir[2]);
                    let dir = Vec3::new(l.direction[0], l.direction[1], l.direction[2]);
                    let dir_n = if dir.length_sq() > 1e-6 {
                        dir.normalized()
                    } else {
                        Vec3::new(0.0, 1.0, 0.0)
                    };
                    let (u, v) = basis(dir_n);
                    let range = l.range.clamp(1.0, 300.0);
                    let draw_cone = |lines: &mut Vec<DevProjectedLine>,
                                     half_angle: f32,
                                     spokes: usize,
                                     col: UiColor| {
                        let a = half_angle.clamp(0.05, core::f32::consts::FRAC_PI_2 - 0.02);
                        let base = apex + dir_n * (range * a.cos());
                        let rad = range * a.sin();
                        push_circle(lines, base, u, v, rad, 16, col);
                        for k in 0..spokes {
                            let ang = (k as f32 / spokes as f32) * core::f32::consts::TAU;
                            let rim = base + u * (rad * ang.cos()) + v * (rad * ang.sin());
                            push_seg(lines, [apex.x, apex.y, apex.z], [rim.x, rim.y, rim.z], col);
                        }
                    };
                    draw_cone(
                        &mut snap.dev_world_lines,
                        l.outer_cone_rad * 0.5,
                        8,
                        col_main,
                    );
                    if l.inner_cone_rad > 0.05 {
                        draw_cone(
                            &mut snap.dev_world_lines,
                            l.inner_cone_rad * 0.5,
                            4,
                            col_inner,
                        );
                    }
                    let tip = apex + dir_n * range;
                    push_seg(
                        &mut snap.dev_world_lines,
                        [apex.x, apex.y, apex.z],
                        [tip.x, tip.y, tip.z],
                        col_main,
                    );
                } else {
                    let c = Vec3::new(l.pos_or_dir[0], l.pos_or_dir[1], l.pos_or_dir[2]);
                    let r = l.range.clamp(0.5, 300.0);
                    push_circle(
                        &mut snap.dev_world_lines,
                        c,
                        Vec3::new(1.0, 0.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                        r,
                        20,
                        col_main,
                    );
                    push_circle(
                        &mut snap.dev_world_lines,
                        c,
                        Vec3::new(1.0, 0.0, 0.0),
                        Vec3::new(0.0, 0.0, 1.0),
                        r,
                        20,
                        col_main,
                    );
                    push_circle(
                        &mut snap.dev_world_lines,
                        c,
                        Vec3::new(0.0, 1.0, 0.0),
                        Vec3::new(0.0, 0.0, 1.0),
                        r,
                        20,
                        col_main,
                    );
                }
            }

            // Vehicle physics vs visual OBB wireframes (`3D-боксы`).
            if self.ui.dev_menu.world_boxes {
                let xform_box =
                    |mat: &openkor_math::Mat3x4, mn: [f32; 3], mx: [f32; 3]| -> [[f32; 3]; 8] {
                        let pts = [
                            [mn[0], mn[1], mn[2]],
                            [mx[0], mn[1], mn[2]],
                            [mx[0], mx[1], mn[2]],
                            [mn[0], mx[1], mn[2]],
                            [mn[0], mn[1], mx[2]],
                            [mx[0], mn[1], mx[2]],
                            [mx[0], mx[1], mx[2]],
                            [mn[0], mx[1], mx[2]],
                        ];
                        let mut out = [[0.0_f32; 3]; 8];
                        for (i, &[x, y, z]) in pts.iter().enumerate() {
                            let p = openkor_math::Vec3::new(x, y, z).transform_point(mat);
                            out[i] = [p.x, p.y, p.z];
                        }
                        out
                    };
                for vb in &self.renderer.last_vehicle_boxes {
                    let phys_col = if vb.is_player {
                        UiColor::GREEN
                    } else {
                        UiColor::CYAN
                    };
                    let phys_corners = xform_box(&vb.physics_mat, vb.bbox_min, vb.bbox_max);
                    push_box_corners(&mut snap.dev_world_lines, &phys_corners, phys_col);

                    let p_pos = Vec3::new(
                        vb.physics_mat.m[9],
                        vb.physics_mat.m[10],
                        vb.physics_mat.m[11],
                    );
                    let v_pos =
                        Vec3::new(vb.visual_mat.m[9], vb.visual_mat.m[10], vb.visual_mat.m[11]);
                    let offset_m = (v_pos - p_pos).length() as f32;
                    if offset_m > 0.02 {
                        let vis_corners = xform_box(&vb.visual_mat, vb.bbox_min, vb.bbox_max);
                        push_box_corners(&mut snap.dev_world_lines, &vis_corners, UiColor::WHITE);
                        let top_v = Vec3::new(
                            0.5 * (vb.bbox_min[0] + vb.bbox_max[0]),
                            0.5 * (vb.bbox_min[1] + vb.bbox_max[1]),
                            vb.bbox_max[2] + 0.5,
                        )
                        .transform_point(&vb.physics_mat);
                        let top = [top_v.x, top_v.y, top_v.z];
                        if let Some((sx, sy)) =
                            project_world_to_screen(&view_4x4, &proj_4x4, top, vw, vh)
                        {
                            snap.dev_box_labels.push(DevProjectedLabel {
                                x: sx,
                                y: sy,
                                line1: format!("off {offset_m:.2}м"),
                                line2: String::new(),
                                color: UiColor::WHITE,
                                dot_only: false,
                            });
                        }
                    }
                }
            }

            // CSM cascade ortho bounds wireframes (`3D-каскады`).
            if self.ui.dev_menu.world_shadow_frusta {
                const CSM_COLORS: [UiColor; 4] = [
                    UiColor::rgba(45, 220, 70, 230),
                    UiColor::rgba(245, 220, 45, 230),
                    UiColor::rgba(250, 120, 30, 230),
                    UiColor::rgba(220, 50, 220, 230),
                ];
                for (ci, corners) in self.renderer.last_csm_boxes.iter().enumerate() {
                    push_box_corners(
                        &mut snap.dev_world_lines,
                        corners,
                        CSM_COLORS[ci % CSM_COLORS.len()],
                    );
                }
            }
        }
        if !self.benchmark_clean_overlays {
            if let Some(cs) = &self.active_cutscene {
                snap.dev_scenario_banner = Some(DevScenarioBanner {
                    running: !cs.finished,
                    error: false,
                    name: cs.def.title.to_owned(),
                    current_step: cs.current_segment,
                    total_steps: cs.total_segments,
                    status_line: cs.status_line(),
                });
            } else if let Some((name, runner)) = &self.dev_scenario_runner {
                snap.dev_scenario_banner = Some(DevScenarioBanner {
                    running: !runner.finished,
                    error: self.dev_scenario_error,
                    name: name.clone(),
                    current_step: runner.ip,
                    total_steps: runner.script.steps.len(),
                    status_line: self.dev_scenario_status.clone(),
                });
            } else if !self.dev_scenario_status.is_empty() {
                snap.dev_scenario_banner = Some(DevScenarioBanner {
                    running: false,
                    error: self.dev_scenario_error,
                    name: String::new(),
                    current_step: 0,
                    total_steps: 0,
                    status_line: self.dev_scenario_status.clone(),
                });
            }
        }

        // Retail 22-row F1 control list (`ShellControlsScreen` `game_shell.cpp:4257-4262`),
        // populated lazily only when the F1 help overlay is open.
        if self.ui.hud.show_f1_keys {
            const F1_ROWS: [(usize, usize); 22] = [
                (41, 1),
                (40, 2),
                (39, 0),
                (38, 3),
                (37, 22),
                (36, 5),
                (35, 6),
                (63, 41),
                (62, 23),
                (64, 40),
                (30, 21),
                (29, 38),
                (65, 43),
                (26, 20),
                (25, 26),
                (24, 27),
                (23, 24),
                (22, 25),
                (21, 35),
                (18, 33),
                (17, 34),
                (102, 28),
            ];
            snap.f1_key_bindings = F1_ROWS
                .iter()
                .map(|&(mess_id, action_id)| {
                    let kb = &self.host.env.input.bindings;
                    let key_name = format_f1_binding_label(
                        kb.primary_keys[action_id],
                        kb.secondary_keys[action_id],
                    );
                    (mess_id, key_name)
                })
                .collect();
        }

        if let Some(pb) = self.playing_replay.as_ref() {
            let camera_led = if self.free_cam.active {
                3
            } else if self.host.world.core.player_view.camera_mode_1400 == 0 {
                1
            } else {
                0
            };
            snap.replay = ReplayHudSnapshot {
                active: true,
                elapsed_ms: pb.elapsed_ms,
                speed: pb.speed_scale,
                paused: pb.paused,
                camera_led,
            };
        }

        if let Some(mp) = &self.host.env.mp_sync {
            snap.mp_mode = if mp.config.is_host { 1 } else { 2 };
            snap.mp_race_type = mp.config.race_type as u8;
            let (entries, _) = self.host.mp_scoreboard();
            snap.score_rows = entries
                .into_iter()
                .map(|e| ScoreRow {
                    name: e.name,
                    value: e.value,
                    is_money: e.is_money,
                })
                .collect();
        }
        for msg in &self.recent_hud_messages {
            snap.radio_messages.push(msg.clone());
        }
        if let Some(note) = &self.last_status_note {
            snap.radio_messages.push(note.clone());
        }
        snap
    }
}

pub(in crate::live_game) fn map_context_panel(ctx: UiContextPanelData) -> ContextPanelSnapshot {
    match ctx {
        UiContextPanelData::WarehouseUnload {
            town_sort_key,
            has_order_for_town,
        } => ContextPanelSnapshot::WarehouseUnload {
            town_sort_key,
            has_order_for_town,
        },
        UiContextPanelData::WarehouseOrder {
            town_sort_key,
            bay,
            cargo_name,
            illegal_name,
            destination,
            reward,
            duration_secs,
            weight_tons,
            volume_m3,
            fragility_pct,
        } => ContextPanelSnapshot::WarehouseOrder {
            town_sort_key,
            bay,
            cargo_name,
            illegal_name,
            destination,
            reward,
            duration_secs,
            weight_tons,
            volume_m3,
            fragility_pct,
        },
        UiContextPanelData::TownBoard {
            town_sort_key,
            rows,
        } => ContextPanelSnapshot::TownBoard {
            town_sort_key,
            rows: rows
                .into_iter()
                .map(|r| TownBoardRow {
                    cargo_name: r.cargo_name,
                    company_bay: r.company_bay,
                    destination: r.destination,
                    duration_secs: r.duration_secs,
                })
                .collect(),
        },
        UiContextPanelData::RoadsidePresent {
            present_id,
            is_trailer,
            cargo_name,
            illegal_name,
            destination,
            reward,
            duration_secs,
            weight_tons,
            volume_m3,
            fragility_pct,
        } => ContextPanelSnapshot::RoadsidePresent {
            present_id,
            is_trailer,
            cargo_name,
            illegal_name,
            destination,
            reward,
            duration_secs,
            weight_tons,
            volume_m3,
            fragility_pct,
        },
        UiContextPanelData::ParkedCarForSale {
            target_pid,
            model_name,
            price,
            power,
            payload,
            is_stolen,
            is_used,
        } => ContextPanelSnapshot::ParkedCarForSale {
            target_pid,
            model_name,
            price,
            power,
            payload,
            is_stolen,
            is_used,
        },
        UiContextPanelData::FreelanceDriverForHire {
            target_pid,
            driver_name,
            tariff,
            vehicle_name,
            vehicle_price,
            vehicle_power,
            vehicle_payload,
            photo_idx,
        } => ContextPanelSnapshot::FreelanceDriverForHire {
            target_pid,
            driver_name,
            tariff,
            vehicle_name,
            vehicle_price,
            vehicle_power,
            vehicle_payload,
            photo_idx,
        },
    }
}

pub(in crate::live_game) fn map_exchange_screen(
    ex: UiExchangeScreenData,
) -> ExchangeScreenSnapshot {
    ExchangeScreenSnapshot {
        total_capital: ex.total_capital,
        cash: ex.cash,
        assets: ex.assets,
        max_bar_value: ex.max_bar_value,
        licences: ex.licences,
        company_logo_idx: ex.company_logo_idx,
        is_licensed: ex.is_licensed,
        drivers: ex
            .drivers
            .into_iter()
            .map(|d| ExchangeDriverRow {
                player_id: d.player_id,
                name: d.name,
                skill_norm: d.skill_norm,
                profit: d.profit,
                vehicle_name: d.vehicle_name,
                photo_idx: d.photo_idx,
                can_swap: d.can_swap,
            })
            .collect(),
    }
}
