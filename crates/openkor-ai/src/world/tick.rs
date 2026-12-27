//! AI world entity streaming (`load_entities`), periodic/one-shot task callbacks,
//! task dispatcher (`dispatch_task` / `run_next_due_task`), main per-frame `tick`
//! (`Ai_Tick`), and unified `start_game` orchestration.

use std::cmp::Ordering;

use openkor_math::safe_sqrt;
use openkor_road::{DVec3, PositionId};
use openkor_vfs::Vfs;

use crate::host::{AiDiagnostic, AiHost};
use crate::ids::{PlayerId, VehicleId};
use crate::world::economy::{format_c_f64, rng_next_raw, vec3_dist};
use crate::world::tasks::TaskKind;
use crate::world::types::StartGameSettings;
use crate::world::{AiWorld, StartGameError, emit_spatial_diag};
use crate::{eq_or_unordered, ge_or_unordered, le_or_unordered, lt_or_unordered};

/// First share threshold value after the initial 0.51 milestone (`Task_Standings` `0x3ff0cccc_cccccccd`).
const STANDINGS_SECOND_THRESHOLD: f64 = f64::from_bits(0x3ff0_cccc_cccc_cccd); // 1.05

/// Retail `AI_MaxInverse`: stronger of two direction vectors as `1.0 / len`, clamping
/// `!(len >= 1.0)` to `1.0` and scaling `len > 400.0` by `3.0`.
#[must_use]
pub(crate) fn ai_max_inverse(rel: [DVec3; 2]) -> f64 {
    let mut best = 0.0;
    for v in rel {
        let mut len = safe_sqrt((v.x * v.x + v.z * v.z) + v.y * v.y);
        if lt_or_unordered(len, 1.0) {
            len = 1.0;
        } else if len > 400.0 {
            len *= 3.0;
        }
        let inv = 1.0 / len;
        if lt_or_unordered(best, inv) {
            best = inv;
        }
    }
    best
}

/// Source handle for a candidate entry ranked in [`AiWorld::load_entities`].
#[derive(Debug, Clone, Copy)]
enum LoadEntrySource {
    Player(PlayerId),
    Present(u32),
    WayPoint(i32),
}

#[derive(Debug, Clone, Copy)]
struct LoadEntry {
    source: LoadEntrySource,
    weight: f64,
    dist: f64,
}

impl AiWorld {
    /// Resolves the live vehicle handle of a `LoadEntry` (`Entry_Vehicle`), re-reading
    /// `Player::vr_id` or `Present::category_flags` dynamically.
    fn load_entry_vehicle(&self, source: LoadEntrySource) -> i32 {
        match source {
            LoadEntrySource::Player(pid) => self.players.get(&pid).map_or(-1, |p| p.vr_id),
            LoadEntrySource::Present(pr_id) => self
                .presents
                .get(&pr_id)
                .map_or(-1, |pr| pr.category_flags as i32),
            LoadEntrySource::WayPoint(vr_id) => vr_id,
        }
    }

    // -----------------------------------------------------------------------
    // Entity streaming, validation, movement, and ghost traffic

    /// Ranks computer players, vehicle presents, and host way-points by nearness to the
    /// anchor vehicle every 9th call, evicting zero-weight or far vehicles and loading
    /// near ones (`Ai_LoadEntities`).
    pub fn load_entities(&mut self, host: &mut dyn AiHost) {
        self.globals.load_tick += 1;
        if self.globals.load_tick > 8 {
            self.globals.load_tick = 0;
        } else if self.globals.load_tick != 0 {
            return;
        }
        self.load_count = self.load_count.wrapping_add(1);

        let anchor_id = self.local_human_player().map(|p| p.id).or_else(|| {
            host.fallback_camera_player()
                .filter(|id| self.players.contains_key(id))
        });
        let Some(anchor_id) = anchor_id else {
            return;
        };
        let (c, anchor_vel) = {
            let pl = &self.players[&anchor_id];
            (
                DVec3::new(pl.transform[9], pl.transform[10], pl.transform[11]),
                pl.vel,
            )
        };
        let q = DVec3::new(
            anchor_vel.x * 0.25,
            anchor_vel.y * 0.25,
            anchor_vel.z * 0.25,
        );
        let human_id = self.local_human_player().map(|p| p.id);

        let mut entries: Vec<LoadEntry> = Vec::new();

        // 1. Computer players.
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((vr_id, is_human, flags, pos, smoothed_speed, live_pos, vel, kind, employer)) =
                self.players.get(&pid).map(|pl| {
                    (
                        pl.vr_id,
                        pl.is_local_human(),
                        pl.flags,
                        pl.pos,
                        pl.smoothed_speed,
                        pl.live_pos(),
                        pl.vel,
                        pl.kind,
                        pl.boss.id,
                    )
                })
            else {
                continue;
            };
            if vr_id != -1 && !host.vehicle_flag_4012(VehicleId::new(vr_id as u32)) {
                continue;
            }
            if is_human {
                continue;
            }
            let rel = if (flags & 1) == 0 && (flags & 4) == 0 {
                let p0 = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
                let rel0 = DVec3::new(p0.x - c.x, p0.y - c.y, p0.z - c.z);
                let mut step = smoothed_speed * 0.25;
                let next = self.advance_player_position(pid, pos, &mut step, false, host);
                let p1 = self.road_net.point_of(next, |d| emit_spatial_diag(host, d));
                // Retail parity: non-live branch subtracts `anchor_vel * 0.25` without `c`.
                let rel1 = DVec3::new(p1.x - q.x, p1.y - q.y, p1.z - q.z);
                [rel0, rel1]
            } else {
                let rel0 = DVec3::new(live_pos.x - c.x, live_pos.y - c.y, live_pos.z - c.z);
                let t = DVec3::new(vel.x * 0.25, vel.y * 0.25, vel.z * 0.25);
                let rel1 = DVec3::new(rel0.x + t.x - q.x, rel0.y + t.y - q.y, rel0.z + t.z - q.z);
                [rel0, rel1]
            };
            let mut w = ai_max_inverse(rel);
            let r = DVec3::new(live_pos.x - c.x, live_pos.y - c.y, live_pos.z - c.z);
            let dist = safe_sqrt((r.y * r.y + r.z * r.z) + r.x * r.x);
            let veh_loaded = vr_id != -1 && host.vehicle_exists(VehicleId::new(vr_id as u32));
            if veh_loaded {
                w *= 1.2;
            }
            let upd = self.player_update_flags_get(pid);
            if upd {
                w *= 1.25;
            }
            if kind == 8 {
                w *= 0.7;
            }
            if (flags & 0x80000) != 0 {
                w *= 1.05;
            }
            if self.globals.load_near != 0 {
                let keep_near = veh_loaded && le_or_unordered(dist, 450.0);
                if !keep_near && !self.player_update_flags_get(pid) && employer != human_id {
                    w = 0.0;
                }
            }
            entries.push(LoadEntry {
                source: LoadEntrySource::Player(pid),
                weight: w,
                dist,
            });
        }

        // 2. Vehicle presents (`state_flags & 32 != 0`).
        for (&pr_id, pr) in &self.presents {
            if (pr.state_flags & 32) == 0 {
                continue;
            }
            let veh = pr.category_flags as i32;
            if veh != -1 && !host.vehicle_flag_4012(VehicleId::new(veh as u32)) {
                continue;
            }
            let rel0 = DVec3::new(pr.pos.x - c.x, pr.pos.y - c.y, pr.pos.z - c.z);
            let rel1 = DVec3::new(rel0.x - q.x, rel0.y - q.y, rel0.z - q.z);
            let mut w = ai_max_inverse([rel0, rel1]);
            let dist = safe_sqrt((rel0.x * rel0.x + rel0.y * rel0.y) + rel0.z * rel0.z);
            if veh != -1 && host.vehicle_exists(VehicleId::new(veh as u32)) {
                w *= 1.2;
            }
            entries.push(LoadEntry {
                source: LoadEntrySource::Present(pr_id),
                weight: w,
                dist,
            });
        }

        // 3. Host-managed way-points (`g_wayPoints67b2b8` / `Way_Point`).
        let wp_count = host.way_point_count();
        for idx in 0..wp_count {
            let Some((fp, veh_opt)) = host.way_point(idx) else {
                continue;
            };
            let id = veh_opt.map_or(-1, |v| v.raw() as i32);
            if id != -1 && !host.vehicle_flag_4012(VehicleId::new(id as u32)) {
                continue;
            }
            let p = DVec3::new(f64::from(fp[0]), f64::from(fp[1]), f64::from(fp[2]));
            let rel0 = DVec3::new(p.x - c.x, p.y - c.y, p.z - c.z);
            let rel1 = DVec3::new(rel0.x - q.x, rel0.y - q.y, rel0.z - q.z);
            let mut w = ai_max_inverse([rel0, rel1]) * 1.05;
            let dist = safe_sqrt((rel0.x * rel0.x + rel0.y * rel0.y) + rel0.z * rel0.z);
            if id != -1 && host.vehicle_exists(VehicleId::new(id as u32)) {
                w *= 1.2;
            }
            entries.push(LoadEntry {
                source: LoadEntrySource::WayPoint(id),
                weight: w,
                dist,
            });
        }

        // Descending weight sort; NaN weights sort to the tail so they are dropped below.
        entries.sort_by(|a, b| {
            b.weight.partial_cmp(&a.weight).unwrap_or_else(|| {
                if a.weight.is_nan() && b.weight.is_nan() {
                    Ordering::Equal
                } else if a.weight.is_nan() {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            })
        });

        // Release zero/tiny-weight vehicles from the tail.
        while let Some(back) = entries.last().copied() {
            if back.weight > 1e-8 {
                break;
            }
            let veh = self.load_entry_vehicle(back.source);
            if veh != -1 && host.vehicle_exists(VehicleId::new(veh as u32)) {
                let veh2 = self.load_entry_vehicle(back.source);
                if veh2 != -1 {
                    host.vehicle_release(self, VehicleId::new(veh2 as u32));
                }
            }
            entries.pop();
        }

        // Load near entries, evicting far loaded entries from the tail when cooldown blocks.
        if !entries.is_empty() {
            let mut last_idx = entries.len() - 1;
            'load_loop: for idx in 0..entries.len() {
                let entry = entries[idx];
                let veh = self.load_entry_vehicle(entry.source);
                if veh != -1 && host.vehicle_exists(VehicleId::new(veh as u32)) {
                    continue;
                }
                if le_or_unordered(entry.dist, self.globals.load_radius) {
                    continue;
                }
                loop {
                    let cur_veh = self.load_entry_vehicle(entry.source);
                    let cur_opt = (cur_veh != -1).then(|| VehicleId::new(cur_veh as u32));
                    if host.vehicle_time_over(cur_opt) {
                        break;
                    }
                    loop {
                        if last_idx <= idx {
                            break 'load_loop;
                        }
                        let lv = self.load_entry_vehicle(entries[last_idx].source);
                        if lv != -1
                            && host.vehicle_exists(VehicleId::new(lv as u32))
                            && entries[last_idx].dist > self.globals.load_radius
                        {
                            break;
                        }
                        last_idx -= 1;
                    }
                    let lv = self.load_entry_vehicle(entries[last_idx].source);
                    if lv != -1 {
                        host.vehicle_release(self, VehicleId::new(lv as u32));
                    }
                    last_idx -= 1;
                }
                let final_veh = self.load_entry_vehicle(entry.source);
                if final_veh == -1 {
                    continue;
                }
                if let LoadEntrySource::Player(pid) = entry.source {
                    let pos = self.get_noncontradictory_position(pid, host);
                    self.set_player_position(pid, pos, host);
                }
                let load_veh = self.load_entry_vehicle(entry.source);
                if load_veh != -1 {
                    host.vehicle_load_resource(self, VehicleId::new(load_veh as u32));
                }
            }
        }

        self.globals.load_radius = 150.0;
        self.globals.load_done = 1;
    }

    /// Validates per-player order quantities and kind-9 dealer invariants (`Ai_CheckPlayers`).
    pub fn check_players(&self, host: &mut dyn AiHost) {
        for pl in self.players.values() {
            if let Some(orders) = pl.active_orders() {
                for ord in orders {
                    let x = ord.quantity;
                    if lt_or_unordered(x, 0.0) || x > 1_000_000.0 {
                        host.on_diagnostic(AiDiagnostic::new(
                            0,
                            100,
                            11684,
                            "Internal error 9903",
                            "",
                            "",
                        ));
                    }
                }
            }
            if pl.kind == 9 {
                if (pl.flags & 4) == 0 {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        100,
                        11691,
                        "Internal error 9967",
                        "",
                        "",
                    ));
                }
                if (pl.flags & 64) == 0 {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        100,
                        11693,
                        "Internal error 9969",
                        "",
                        "",
                    ));
                }
                if pl.state != 256 {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        100,
                        11695,
                        "Internal error 9971",
                        "",
                        "",
                    ));
                }
            }
            if pl.state == 256 && pl.kind != 9 {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    11700,
                    "Internal error 9972",
                    "",
                    "",
                ));
            }
        }
    }

    /// Per-player deal/sale/hire timeout and abstract road movement step (`Ai_ProcessMove`).
    pub fn process_move(&mut self, player_id: PlayerId, host: &mut dyn AiHost) {
        let now = self.globals.last_event_time;
        if let Some(pl) = self.players.get(&player_id)
            && pl.state == 256
            && (pl.flags & 4) != 0
            && now >= pl.deal_time
            && let Some(cls) = pl.market_class
            && let Some(mc) = self.globals.market_classes.get(cls)
            && mc.busy_count >= mc.target_count
        {
            let _ = self.go_idle(player_id, host);
        }

        if let Some(pl) = self.players.get(&player_id)
            && pl.state == 257
            && (pl.flags & 4) != 0
            && now >= pl.deal_time
            && self.globals.dealers_busy >= self.globals.dealers_target
        {
            let _ = self.go_idle(player_id, host);
        }

        if let Some(pl) = self.players.get(&player_id)
            && (pl.flags & 4) != 0
            && pl.state != 257
            && pl.state != 256
            && (self.globals.first_start_flag || now >= pl.deal_time)
        {
            self.player_end_deal(player_id, host);
        }

        if let Some(pl) = self.players.get(&player_id)
            && (pl.flags & 0x0800_0000) != 0
            && now >= pl.deal_time
        {
            self.player_end_deal(player_id, host);
        }

        let should_advance = self
            .players
            .get(&player_id)
            .is_some_and(|pl| (pl.flags & 1) == 0 && (pl.flags & 4) == 0);
        if should_advance {
            let raw_d = self.prescribe_advance(player_id, host);
            let mut d = self.limit_advance_by_leader(player_id, raw_d, host);
            self.advance_player_step(player_id, &mut d, host);
            let _ = self.ai_player_event(player_id, 4, 0, host);
        }
    }

    /// Periodic ghost traffic culling and spawning around the local human (`Ai_CheckPlayersNear` / `updateGhosts`).
    pub fn check_players_near(&mut self, host: &mut dyn AiHost) {
        if self.globals.load_done == 0 {
            return;
        }
        let Some((human_id, at, human_pos, human_state)) = self
            .local_human_player()
            .map(|p| (p.id, p.live_pos(), p.pos, p.state))
        else {
            return;
        };
        let _ = human_id;
        let now = self.globals.last_event_time;

        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((kind, vr_id, live_pos, created_time)) = self
                .players
                .get(&pid)
                .map(|p| (p.kind, p.vr_id, p.live_pos(), p.created_time))
            else {
                continue;
            };
            if kind != 8 {
                continue;
            }
            let veh_exists = vr_id != -1 && host.vehicle_exists(VehicleId::new(vr_id as u32));
            let mut mark = false;
            if !veh_exists {
                let dx = live_pos.x - at.x;
                let dy = live_pos.y - at.y;
                let dz = live_pos.z - at.z;
                if safe_sqrt(dx * dx + dy * dy + dz * dz) < 100.0 {
                    mark = true;
                }
            }
            if !mark {
                let mut check = true;
                if veh_exists {
                    let dx = live_pos.x - at.x;
                    let dy = live_pos.y - at.y;
                    let dz = live_pos.z - at.z;
                    if le_or_unordered(safe_sqrt(dy * dy + dz * dz + dx * dx), 330.0) {
                        check = false;
                    }
                }
                if check {
                    if now - created_time > 72.0 {
                        mark = true;
                    } else {
                        let dx = live_pos.x - at.x;
                        let dy = live_pos.y - at.y;
                        let dz = live_pos.z - at.z;
                        mark = safe_sqrt(dy * dy + dz * dz + dx * dx) > 700.0;
                    }
                }
            }
            if mark && let Some(pl) = self.players.get_mut(&pid) {
                pl.flags |= 0x20000;
            }
        }

        if self.globals.load_near != 0 {
            let pids2: Vec<PlayerId> = self.players.keys().copied().collect();
            for pid in pids2 {
                let should_mark = self.players.get(&pid).is_some_and(|p| {
                    p.kind == 8
                        && !(p.vr_id != -1 && host.vehicle_exists(VehicleId::new(p.vr_id as u32)))
                });
                if should_mark && let Some(pl) = self.players.get_mut(&pid) {
                    pl.flags |= 0x20000;
                }
            }
        }

        self.kill_delayed_players(host);

        if self.globals.load_near != 0
            || self.globals.kind_counts[8] >= self.settings.counts[8]
            || human_state == 5
        {
            return;
        }
        if !host.vehicle_time_over(None) && (rng_next_raw(&mut self.world_rng) & 1) == 0 {
            return;
        }

        let room = self
            .road_net
            .road_parameters(human_pos, |d| emit_spatial_diag(host, d))
            .room_id;

        const RADIUS: f64 = 160.0;
        let mut found_pos: Option<PositionId> = None;
        let mut found_width = 0.0;
        let mut found_surface = 0u32;
        for _ in 0..8 {
            let r = rng_next_raw(&mut self.world_rng);
            let a = f64::from(r % 628_318) * 1e-5;
            let c = a.cos();
            let s = a.sin();
            let v = DVec3::new(
                RADIUS * c + RADIUS * c + at.x,
                s * RADIUS + s * RADIUS + at.y,
                at.z,
            );
            let pos = self
                .road_net
                .get_position_id_ex(room, v, |d| emit_spatial_diag(host, d));
            let info = self
                .road_net
                .road_parameters(pos, |d| emit_spatial_diag(host, d));
            if (info.flags & 0x50) != 0 {
                continue;
            }
            let p = self.road_net.point_of(pos, |d| emit_spatial_diag(host, d));
            let dx = p.x - at.x;
            let dy = p.y - at.y;
            let dz = p.z - at.z;
            if ge_or_unordered(safe_sqrt(dx * dx + dy * dy + dz * dz), RADIUS) {
                found_pos = Some(pos);
                found_width = info.width;
                found_surface = info.surface_kind;
                break;
            }
        }
        let Some(pos) = found_pos else {
            return;
        };

        let mut q = safe_sqrt(found_width * 0.071_428_571_428_571_42);
        if found_surface == 2 {
            q *= 0.5;
        } else if found_surface == 3 {
            q *= 0.25;
        }
        let roll = rng_next_raw(&mut self.world_rng) % 1000;
        if q * 1000.0 > f64::from(roll) {
            let _ = self.new_player_at(pos, host);
        }
    }

    // -----------------------------------------------------------------------
    // Periodic task callbacks

    /// Periodic company hiring/firing balance (`Ai_HireTask` / `updateCompanies`).
    pub fn hire_task(&mut self, host: &mut dyn AiHost) {
        if self.count_busy_traders() < self.free_cars() {
            let has_hired = self.player_id_rank() >= self.globals.i66c700;
            let mut best: Option<PlayerId> = None;
            let mut best_key = 0.0;
            for (&pid, pl) in &self.players {
                if pl.licences.is_empty()
                    || ge_or_unordered(best_key, pl.money)
                    || pl.kind != 2
                    || pl.state == 257
                {
                    continue;
                }
                let empty = pl.hired_drivers.is_empty();
                let skip = if has_hired {
                    empty
                } else {
                    !empty || pl.boss.id.is_some()
                };
                if skip {
                    continue;
                }
                best_key = pl.money;
                best = Some(pid);
            }
            if let Some(boss_id) = best
                && let Some(pick_id) = self.pick_random_free_hire_candidate()
            {
                let _ = self.player_hire(boss_id, pick_id, host);
            }
        }

        let free_count = self
            .players
            .keys()
            .filter(|&&pid| self.player_free_trader(pid))
            .count();
        if free_count > 1 {
            return;
        }
        let Some(m_id) = self.players_min_key(host) else {
            return;
        };
        let Some((keep_money, employer, m_kind)) = self
            .players
            .get(&m_id)
            .map(|p| (p.money, p.boss.id, p.kind))
        else {
            return;
        };
        if let Some(boss_id) = employer {
            let _ = self.player_give_back_cargo(boss_id, m_id, 0, host);
            if self
                .players
                .get(&m_id)
                .and_then(|p| p.boss.id)
                .and_then(|bid| self.players.get(&bid))
                .is_some_and(|b| b.kind == 1)
            {
                let msg = self.message_text("EMPLOYEE_QUIT", host).to_owned();
                host.on_hud_message(&msg);
            }
            return;
        }
        loop {
            let last_ref = self
                .players
                .get(&m_id)
                .and_then(|p| p.hired_drivers.last().map(|e| e.id));
            let Some(emp_opt) = last_ref else {
                break;
            };
            match emp_opt {
                Some(emp_id) => {
                    if self.player_give_back_cargo(m_id, emp_id, 0, host) != 0
                        && let Some(pl) = self.players.get_mut(&m_id)
                    {
                        pl.hired_drivers.pop();
                    }
                }
                None => {
                    if let Some(pl) = self.players.get_mut(&m_id) {
                        pl.hired_drivers.pop();
                    }
                }
            }
        }
        if m_kind == 1 {
            let msg = self.message_text("EMPLOYEES_QUIT", host).to_owned();
            host.on_hud_message(&msg);
        }
        if let Some(pl) = self.players.get_mut(&m_id) {
            pl.money = keep_money;
        }
        if self.globals.i66c700 > 1 {
            self.globals.i66c700 -= 1;
        }
    }

    /// Expires due town offers and refills empty route slots (`Task_FormOrders` / `formOrders`).
    pub fn task_form_orders(&mut self, host: &mut dyn AiHost) {
        let mut dt = self.globals.last_event_time - self.globals.last_human_load_time;
        if dt < 0.0 {
            dt = -dt;
        }
        if lt_or_unordered(dt, 20.0) || self.globals.scenario != 0 {
            return;
        }
        let now = self.globals.last_event_time;
        for ti in 0..self.towns.len() {
            if self.towns[ti].entries.is_empty() {
                continue;
            }
            for entry in &mut self.towns[ti].entries {
                if (entry.flags & 9) != 0 {
                    continue;
                }
                if entry
                    .slot0
                    .as_ref()
                    .is_some_and(|g| ge_or_unordered(now, g.timestamp))
                {
                    entry.slot0 = None;
                }
                if entry
                    .slot1
                    .as_ref()
                    .is_some_and(|g| ge_or_unordered(now, g.timestamp))
                {
                    entry.slot1 = None;
                }
            }
            if self.towns[ti].merchandise_ids.is_empty() {
                continue;
            }
            let entry_count = self.towns[ti].entries.len();
            for ei in 0..entry_count {
                if (self.towns[ti].entries[ei].flags & 9) != 0 {
                    continue;
                }
                if self.towns[ti].entries[ei].slot0.is_none() {
                    let g = self.new_goods(ti, ei, 0, host);
                    self.towns[ti].entries[ei].slot0 = g;
                }
                if self.towns[ti].entries[ei].slot1.is_none() {
                    let g = self.new_goods(ti, ei, 1, host);
                    self.towns[ti].entries[ei].slot1 = g;
                }
            }
        }
    }

    /// Updates player distance filters and team market-share ratings (`Task_Standings` / `updateRating`).
    pub fn task_standings(&mut self, host: &mut dyn AiHost) {
        for pl in self.players.values_mut() {
            let dist = pl.d752;
            let _ = pl.filter728.update(dist);
            pl.d752 = 0.0;
        }
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        let mut total = 0.0;
        for &pid in &pids {
            total += self.player_cost_a(pid, host);
        }
        if eq_or_unordered(total, 0.0) {
            return;
        }
        for &pid in &pids {
            let mut y = 0.0;
            let (is_independent, emp_ids): (bool, Vec<PlayerId>) = self
                .players
                .get(&pid)
                .map(|p| {
                    (
                        p.boss.id.is_none(),
                        p.hired_drivers.iter().filter_map(|e| e.id).collect(),
                    )
                })
                .unwrap_or((false, Vec::new()));
            if is_independent {
                y = self.player_cost_a(pid, host);
                for emp_id in emp_ids {
                    y += self.player_cost_a(emp_id, host);
                }
            }
            let share = y / total;
            let mut crossed = false;
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.team_cost = y;
                pl.rating = share;
                if ge_or_unordered(pl.rating, self.globals.d710) && pl.b776 == 0 {
                    pl.b776 = 1;
                    crossed = true;
                }
            }
            if crossed {
                self.globals.d710 = STANDINGS_SECOND_THRESHOLD;
                self.globals.allow_kind7 = true;
                let _ = self.ai_player_event(pid, 12, 0, host);
            }
        }
        if let Some(h_id) = self.local_human_player().map(|p| p.id) {
            let mut crossed = false;
            if let Some(pl) = self.players.get_mut(&h_id)
                && ge_or_unordered(pl.rating, self.globals.d710)
                && pl.b776 == 0
            {
                pl.b776 = 1;
                crossed = true;
            }
            if crossed {
                self.globals.d710 = STANDINGS_SECOND_THRESHOLD;
                self.globals.allow_kind7 = true;
                let _ = self.ai_player_event(h_id, 12, 0, host);
            }
        }
    }

    /// Periodic dealer/parking cleanup and market replenishment (`Task_Waiting` / `updateDealers`).
    pub fn task_waiting(&mut self, host: &mut dyn AiHost) {
        self.players_drop_idle_far(host);
        self.players_drop_far(host);
        self.markets_grow(720.0, host);
    }

    /// Deducts and announces expired orders carried by the local human (`Task_OrdersExpired`).
    pub fn task_orders_expired(&mut self, host: &mut dyn AiHost) {
        let Some(h_id) = self.local_human_player().map(|p| p.id) else {
            return;
        };
        let (any, lost) = self.orders_remove_expired(h_id, host);
        if let Some(pl) = self.players.get_mut(&h_id) {
            pl.money -= lost;
        }
        if any {
            self.player_check_goods(h_id);
            self.player_check_town_aa(h_id, host);
            if let Some(pl) = self.players.get_mut(&h_id) {
                pl.refresh_flags();
            }
            let _ = self.ai_player_event(h_id, 13, 0, host);
            let fmt = self.message_text("ORDER_EXPIRED", host).to_owned();
            let text = format_c_f64(&fmt, lost);
            host.on_hud_message(&text);
            host.on_apply_cargo(self);
            self.add_to_banner(lost);
            self.flush_event_banner(8, "", host);
            // Deviation DEV-054: trip aborted (order expired) achievement signal.
            host.on_achievement_signal(crate::host::AiAchievementSignal::TripAborted);
        }
        self.player_check_bankrupt(h_id);
    }

    /// Expires overdue orders inside stray trailer presents (`Task_PresentOrdersExpired`).
    pub fn task_present_orders_expired(&mut self) {
        let now = self.globals.last_event_time;
        for pr in self.presents.values_mut() {
            if pr.active_flag == 0 {
                continue;
            }
            let Some(veh) = pr.vehicle.as_mut() else {
                continue;
            };
            if veh.orders.is_empty() {
                continue;
            }
            veh.orders.retain(|ord| le_or_unordered(now, ord.deadline));
            if veh.orders.is_empty() {
                pr.state_flags &= !0x40u32;
                pr.created_time = now;
                self.globals.present_counts[1] += 1;
                self.globals.present_counts[3] -= 1;
            }
        }
    }

    /// Drops empty stray semitrailer presents older than 1200 s and farther than 5000 m (`Task_DropOldPresents`).
    pub fn task_drop_old_presents(&mut self, host: &mut dyn AiHost) {
        let Some(h_pos) = self
            .local_human_player()
            .map(|p| DVec3::new(p.transform[9], p.transform[10], p.transform[11]))
        else {
            return;
        };
        let now = self.globals.last_event_time;
        loop {
            let victim = self
                .presents
                .iter()
                .find(|(_, pr)| {
                    if le_or_unordered(now - pr.created_time, 1200.0) {
                        return false;
                    }
                    if pr.active_flag == 0 {
                        return false;
                    }
                    let Some(veh) = pr.vehicle.as_ref() else {
                        return false;
                    };
                    if !veh.orders.is_empty() {
                        return false;
                    }
                    let dx = h_pos.x - pr.pos.x;
                    let dy = h_pos.y - pr.pos.y;
                    let dz = h_pos.z - pr.pos.z;
                    safe_sqrt((dy * dy + dz * dz) + dx * dx) > 5000.0
                })
                .map(|(&id, _)| id);
            let Some(pr_id) = victim else {
                break;
            };
            self.destroy_present(pr_id, host);
        }
    }

    /// Drops parked/race presents (`(flags & 0x400) == 0 && (flags & 0xf0) == 0x80`) older than
    /// 900 s and farther than 2000 m, freeing their trashbox spot (`Task_DropOldRacePresents`).
    pub fn task_drop_old_race_presents(&mut self, host: &mut dyn AiHost) {
        let Some(h_pos) = self
            .local_human_player()
            .map(|p| DVec3::new(p.transform[9], p.transform[10], p.transform[11]))
        else {
            return;
        };
        let now = self.globals.last_event_time;
        loop {
            let victim = self
                .presents
                .iter()
                .find(|(_, pr)| {
                    let fl = pr.state_flags;
                    if (fl & 0x400) != 0 || (fl & 0xF0) != 0x80 {
                        return false;
                    }
                    if le_or_unordered(now - pr.created_time, 900.0) {
                        return false;
                    }
                    let dx = h_pos.x - pr.pos.x;
                    let dy = h_pos.y - pr.pos.y;
                    let dz = h_pos.z - pr.pos.z;
                    safe_sqrt((dy * dy + dz * dz) + dx * dx) > 2000.0
                })
                .map(|(&id, pr)| (id, pr.trashbox_idx));
            let Some((pr_id, tb_idx)) = victim else {
                break;
            };
            if tb_idx == -1 {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    1,
                    10638,
                    "Internal error 09768",
                    "",
                    "",
                ));
            } else if let Some(tb) = self.trashboxes.get_mut(tb_idx as usize) {
                tb.active_count -= 1;
            }
            self.destroy_present(pr_id, host);
        }
    }

    /// Detects road traffic jams (`> 2` slow players pairwise within 20 m) and sets
    /// `globals.load_near` (`Task_TrafficJam` / `detectJams`).
    pub fn task_traffic_jam(&mut self, host: &dyn AiHost) {
        self.globals.load_near = 0;
        let slow = self.players_slow_list(host);
        if slow.len() > 2 {
            let mut count = 0usize;
            for i in 0..slow.len() {
                for j in 0..i {
                    let Some(pi) = self.players.get(&slow[i]).map(|p| p.live_pos()) else {
                        continue;
                    };
                    let Some(pj) = self.players.get(&slow[j]).map(|p| p.live_pos()) else {
                        continue;
                    };
                    if ge_or_unordered(vec3_dist(pi, pj), 20.0) {
                        continue;
                    }
                    if let Some(pl) = self.players.get_mut(&slow[i])
                        && (pl.flags & 2) == 0
                    {
                        pl.flags |= 2;
                        count += 1;
                    }
                    if let Some(pl) = self.players.get_mut(&slow[j])
                        && (pl.flags & 2) == 0
                    {
                        pl.flags |= 2;
                        count += 1;
                    }
                }
            }
            for &pid in &slow {
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.flags &= !2u32;
                }
            }
            if count > 2 {
                self.globals.load_near = 1;
            }
        }
    }

    /// Triggers service ambient/recovery notifications for services farther than 1000 m
    /// from the camera (`Task_FarSounds` / `recoverServices`).
    pub fn task_far_sounds(&self, host: &mut dyn AiHost) {
        for svc in &self.services {
            let dx = self.camera_pos.x - svc.pos.x;
            let dy = self.camera_pos.y - svc.pos.y;
            let dz = self.camera_pos.z - svc.pos.z;
            if ge_or_unordered(1000.0, safe_sqrt((dy * dy + dz * dz) + dx * dx)) {
                continue;
            }
            for &id in &svc.extra_ints {
                host.on_service_sound((id as u32) % 1000);
            }
        }
    }

    /// Emits navigator turn sign events when a loaded non-human player within 100 m of the
    /// camera changes turn sign (`Task_ChangeLanes` / `changeLanes`).
    pub fn task_change_lanes(&mut self, host: &mut dyn AiHost) {
        self.change_lanes_count = self.change_lanes_count.wrapping_add(1);
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((vr_id, kind, pt, prev_sign)) = self.players.get(&pid).map(|pl| {
                let pt = if (pl.flags & 1) != 0 {
                    DVec3::new(pl.transform[9], pl.transform[10], pl.transform[11])
                } else {
                    pl.world_pos
                };
                (pl.vr_id, pl.kind, pt, pl.last_nav_sign)
            }) else {
                continue;
            };
            if vr_id == -1
                || !host.vehicle_exists(VehicleId::new(vr_id as u32))
                || kind == 1
                || self.player_at_target(pid)
            {
                continue;
            }
            if ge_or_unordered(vec3_dist(pt, self.camera_pos), 100.0) {
                continue;
            }
            let sign = self.navigator_turn(pid, host);
            if prev_sign == sign {
                continue;
            }
            let _ = self.ai_player_event(pid, sign, 0, host);
            if let Some(pl) = self.players.get_mut(&pid) {
                pl.last_nav_sign = sign;
            }
        }
    }

    /// Randomly damages cargo of kind-2 computer truckers (`impact = 4.0`) when a roll against
    /// their driver profile's `skill_b` fails (`Task_RandomHits` / `damageCargo`).
    pub fn task_random_hits(&mut self, host: &mut dyn AiHost) {
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((kind, place_id)) = self.players.get(&pid).map(|p| (p.kind, p.place_id))
            else {
                continue;
            };
            if kind != 2 {
                continue;
            }
            let val = if place_id >= 0 {
                self.names.get(place_id as usize).map_or(1.0, |n| n.skill_b)
            } else {
                1.0
            };
            let roll = rng_next_raw(&mut self.world_rng) % 1_000_000;
            if le_or_unordered(val * 1_000_000.0, f64::from(roll)) {
                self.hit_player(pid, 4.0, host);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Task dispatch, main tick loop, and unified start_game

    /// Dispatches a single scheduled [`TaskKind`] (all 20 periodic and 4 one-shot tasks).
    pub fn dispatch_task(&mut self, kind: TaskKind, host: &mut dyn AiHost) {
        match kind {
            TaskKind::FormOrders => self.task_form_orders(host),
            TaskKind::UpdateRating => self.task_standings(host),
            TaskKind::UpdatePresents => self.place_presents(720.0, host),
            TaskKind::UpdateGhosts => self.check_players_near(host),
            TaskKind::UpdateDealers => self.task_waiting(host),
            TaskKind::ObstaclesTask => self.switch_obstacle_to_random(host),
            TaskKind::UpdateAmbushes => self.update_ambushes(host),
            TaskKind::ProvideRacesRegular => self.fill_start_grid(host),
            TaskKind::ProvideCompetitionRegular => self.add_competitor(host),
            TaskKind::UpdateCompanies => self.hire_task(host),
            TaskKind::ExpirePlayerOrders => self.task_orders_expired(host),
            TaskKind::ExpirePresentOrders => self.task_present_orders_expired(),
            TaskKind::DestroyStraySemitrailers => self.task_drop_old_presents(host),
            TaskKind::ExpireParkedCars => self.task_drop_old_race_presents(host),
            TaskKind::UpdateChasedCars => self.update_chased_cars(host),
            TaskKind::MarkAmbushes => self.mark_ambushes(),
            TaskKind::DetectJams => self.task_traffic_jam(host),
            TaskKind::RecoverServices => self.task_far_sounds(host),
            TaskKind::ChangeLanes => self.task_change_lanes(host),
            TaskKind::DamageCargo => self.task_random_hits(host),
            TaskKind::PickPresent { player, present_id } => {
                if self.players.contains_key(&player) && self.presents.contains_key(&present_id) {
                    self.pick_present(player, present_id, host);
                }
            }
            TaskKind::Bankrupt { player } => {
                if let Some(pl) = self.players.get_mut(&player) {
                    if pl.money < 0.0 {
                        pl.flags |= 0x10000;
                    } else {
                        pl.flags &= !0x10000;
                    }
                    let fire = (pl.flags & 0x10000) != 0 && pl.is_local_human();
                    if fire {
                        let _ = self.ai_player_event(player, 12, 0, host);
                    }
                }
            }
            TaskKind::Bribe { player } => {
                if self.players.contains_key(&player) {
                    self.clean_before_law(player, host);
                }
            }
            TaskKind::Forfeit { amount_bits } => {
                self.add_to_banner(f64::from_bits(amount_bits));
                self.flush_event_banner(6, "", host);
            }
        }
    }

    /// Executes at most one due scheduled task (`Tasks_RunDue`) using `globals.last_event_time`
    /// as the task clock, dispatching through [`Self::dispatch_task`].
    pub fn run_next_due_task(&mut self, host: &mut dyn AiHost) -> Option<TaskKind> {
        let now = self.globals.last_event_time;
        let task = self.scheduler.pop_next_due(|| now)?;
        let kind = task.kind;
        self.dispatch_task(kind, host);
        let post_now = self.globals.last_event_time;
        self.scheduler.finish_due_task(
            task,
            || post_now,
            &mut self.world_rng,
            &mut self.globals.obstacle_next_time,
        );
        Some(kind)
    }

    /// Main per-frame AI simulation tick (`Ai_Tick`).
    pub fn tick(&mut self, host: &mut dyn AiHost) {
        self.globals.last_event_time = host.game_time();
        self.scheduler.active = true;
        let now = self.globals.last_event_time;
        self.globals.last_police_time = now;
        self.globals.d190 = now - self.globals.start_time;

        self.check_players(host);
        if let Some(h) = self.local_human_player() {
            self.camera_pos = DVec3::new(h.transform[9], h.transform[10], h.transform[11]);
        }

        self.globals.load_i68d134 += 1;
        if self.globals.load_flag_66c60a {
            self.globals.load_tick = 200;
            self.load_entities(host);
            self.globals.load_flag_66c60a = false;
        }

        let _ = self.run_next_due_task(host);
        self.kill_delayed_players(host);
        if !self.globals.network_mode {
            self.create_players(host);
        }

        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let Some((flags, state)) = self.players.get(&pid).map(|p| (p.flags, p.state)) else {
                continue;
            };
            if self.globals.network_mode && (flags & 0x100) != 0 {
                continue;
            }
            self.process_move(pid, host);
            if self.globals.scenario == 0 {
                self.player_expire_licences_hud(pid, host);
            }
            let cur_state = self.players.get(&pid).map_or(state, |p| p.state);
            if self.globals.scenario == 1 || (self.globals.scenario == 0 && cur_state == 5) {
                self.race_next_checkpoint(pid, host);
            }
            if self.globals.scenario == 2 {
                self.race_update_progress(pid, host);
            }
            self.act_on_semi_arrival(pid, host);
            if self.player_idle(pid) {
                self.act_on_arrival(pid, host);
            }
        }

        self.provide_noncontradictory_positions(host);
        if self.globals.scenario == 0 {
            self.human_race_tick(host);
        }
        self.calculate_player_speeds_and_fares(host);
        self.load_entities(host);

        if self.globals.scenario == 0 {
            self.update_advancements_regular(host);
        }
        self.report_competition_state(host);
        self.update_player_rooms(host);
        self.update_player_boxes(host);
        self.net_add_player_states(host);
        self.globals.last_speed_time = self.globals.last_police_time;
    }

    /// Unified `Ai_StartGame`: prepares world files/settings (optionally restoring `saved_xai`),
    /// populates a fresh world + presents when not restoring a host save, and finalizes rooms,
    /// market/dealer counters, and the 20 periodic tasks.
    pub fn start_game(
        &mut self,
        vfs: &dyn Vfs,
        saved_xai: Option<&[u8]>,
        flags: u32,
        settings: Option<&StartGameSettings>,
        host: &mut dyn AiHost,
    ) -> Result<(), StartGameError> {
        let mut stepper = crate::world::AiStartGameStepper::new(
            saved_xai.map(ToOwned::to_owned),
            flags,
            settings.cloned(),
        );
        loop {
            match stepper.step(self, vfs, host, usize::MAX)? {
                crate::world::AiLoadStepResult::Continue(_) => {}
                crate::world::AiLoadStepResult::Done => return Ok(()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use openkor_road::{
        RoadEdgeGeom, RoadNetwork, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom,
    };
    use openkor_vfs::MemoryVfs;

    use super::*;
    use crate::drivers::CARGO_ITEM_SLOTS;
    use crate::host::NullAiHost;
    use crate::world::actors::new_driver_vehicle;
    use crate::world::roads::tests::build_way_bytes;
    use crate::world::tasks::ScheduledTask;
    use crate::world::types::{
        DriverRole, DriverSex, Merchandise, ModuleRecord, NameEntry, NodeMeta, Obstacle,
        PlayerOrder, Present, ResourceEntry, ResourceOption, Service, SwitchBinding, Town,
        TownEntry, TrashboxDescr, TrashboxKind, VehicleClass, VehicleDescr,
    };

    fn make_tick_world() -> (AiWorld, NullAiHost) {
        let mut net = RoadNetwork::new();
        net.rooms.push(RoomGeom {
            name: Some("r0".to_owned()),
            module_name: Some("m0".to_owned()),
            objects: Vec::new(),
            edges: Vec::new(),
        });
        let coords = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(200.0, 0.0, 0.0),
            DVec3::new(500.0, 0.0, 0.0),
            DVec3::new(1500.0, 0.0, 0.0),
        ];
        for pos in coords {
            net.nodes.push(RoadNodeGeom {
                pos,
                flags: 64 | 1 | 2,
                room_id: 0,
                module_id: 0,
                room_name: Some("r0".to_owned()),
                module_name: Some("m0".to_owned()),
                edges_out: Vec::new(),
                edges_in: Vec::new(),
            });
        }
        let mut eid = 0i32;
        for i in 0..(coords.len() - 1) {
            for &(a, b) in &[(i, i + 1), (i + 1, i)] {
                let mut obj = RoadObjectGeom::new(
                    0,
                    0,
                    RoadObjectShape::from_polyline(vec![coords[a], coords[b]]),
                );
                obj.flags = 128;
                net.edges.push(RoadEdgeGeom {
                    id: eid,
                    from_node: a as i32,
                    to_node: b as i32,
                    objects: vec![obj],
                    ..RoadEdgeGeom::default()
                });
                net.nodes[a].edges_out.push(eid);
                net.nodes[b].edges_in.push(eid);
                eid += 1;
            }
        }
        net.finish_network();
        net.collect_room_edges();

        let mut world = AiWorld::new();
        world.road_net = net;
        world.modules.push(ModuleRecord {
            name: "m0".to_owned(),
            index: 0,
            total_len: 1500.0,
        });
        world.node_meta = (0..4)
            .map(|i| NodeMeta {
                name: format!("node_{i}"),
                ..NodeMeta::default()
            })
            .collect();
        for (i, m) in world.node_meta.iter().enumerate() {
            world.node_name_map.insert(m.name.clone(), i);
        }
        world.messages = vec![
            ("ORDER_EXPIRED".to_owned(), "Expired %.0f".to_owned()),
            ("EMPLOYEE_QUIT".to_owned(), "Emp quit".to_owned()),
            ("EMPLOYEES_QUIT".to_owned(), "All quit".to_owned()),
            ("X_DAMAGED".to_owned(), "Damaged %.0f".to_owned()),
            ("ORDER_LOST".to_owned(), "Lost".to_owned()),
            ("FINE_SPEEDING".to_owned(), "Speeding %.0f".to_owned()),
        ];
        world.resources = (0..CARGO_ITEM_SLOTS)
            .map(|i| ResourceEntry {
                id: format!("res{i}"),
                options: vec![ResourceOption {
                    label: "base".to_owned(),
                    factor: 0.0,
                }],
            })
            .collect();
        world.merchandise = vec![Merchandise {
            id: "CARGO_0".to_owned(),
            weight_per_unit: 10.0,
            volume_per_unit: 5.0,
            base_price: 0.2,
            max_price: 400.0,
            flags: 16,
            fragility: 0.5,
            category: 1,
            price_scale: 1.0,
            display_name: "Cargo 0".to_owned(),
        }];
        world.vehicles = vec![
            VehicleDescr {
                index: 0,
                id: "TRUCK_0".to_owned(),
                class: VehicleClass::Lorry,
                owner_kind: 2,
                tech_type_idx: 0,
                weight_param: 20_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2],
                ..VehicleDescr::default()
            },
            VehicleDescr {
                index: 1,
                id: "SEMI_0".to_owned(),
                class: VehicleClass::Semitrailer,
                owner_kind: 2,
                tech_type_idx: 1,
                weight_param: 12_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2],
                ..VehicleDescr::default()
            },
            VehicleDescr {
                index: 2,
                id: "TRUCK_BIG".to_owned(),
                class: VehicleClass::Lorry,
                owner_kind: 2,
                tech_type_idx: 2,
                weight_param: 30_000.0,
                cost_ratio: 1.0,
                allowed_kinds: vec![1, 2],
                ..VehicleDescr::default()
            },
        ];
        world.names = vec![NameEntry {
            name: "Driver0".to_owned(),
            sex: DriverSex::Male,
            role: DriverRole::Trucker,
            skill_a: 0.0,
            skill_b: 0.0, // forces Task_RandomHits to hit
            ..NameEntry::default()
        }];
        world.towns = vec![
            Town {
                name: "t0".to_owned(),
                title: "Town 0".to_owned(),
                sort_key: 0,
                entries: vec![TownEntry {
                    node_id: 0,
                    flags: 0,
                    slot0: None,
                    slot1: None,
                }],
                merchandise_ids: vec![0],
                town_costs: vec![0.0, 200.0],
                unload_node: 0,
                primary_node: 0,
                ..Town::default()
            },
            Town {
                name: "t1".to_owned(),
                title: "Town 1".to_owned(),
                sort_key: 1,
                entries: vec![TownEntry {
                    node_id: 1,
                    flags: 1,
                    slot0: None,
                    slot1: None,
                }],
                merchandise_ids: vec![0],
                town_costs: vec![200.0, 0.0],
                unload_node: 1,
                primary_node: 1,
                ..Town::default()
            },
        ];
        world.trashboxes = vec![TrashboxDescr {
            id: "tb_park".to_owned(),
            model_name: "m_park".to_owned(),
            kind: TrashboxKind::Parked,
            model_idx: 1,
            variant: 1,
            active_count: 1,
        }];
        world.globals.last_event_time = 200.0;
        world.globals.world_loaded = true;
        let mut host = NullAiHost {
            game_time: 200.0,
            ai_event_return: 1,
            ..NullAiHost::new()
        };
        host.car_type_costs.insert(0, (500.0, 500.0));
        host.car_type_costs.insert(1, (800.0, 800.0));
        host.car_type_costs.insert(2, (900.0, 900.0));
        (world, host)
    }

    #[test]
    fn load_entities_throttling_eviction_loading_and_way_points() {
        let (mut world, mut host) = make_tick_world();
        let human = world.add_player("human");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.pos = PositionId::at_node(0);
            h.transform[9] = 0.0;
            h.transform[10] = 0.0;
            h.transform[11] = 0.0;
        }

        // Near unloaded computer player (dist = 200 > load_radius 150 -> eligible to load).
        let near_ai = world.add_player("near_ai");
        {
            let p = world.players.get_mut(&near_ai).unwrap();
            p.kind = 2;
            p.vr_id = 10;
            p.pos = PositionId::at_node(1);
            p.world_pos = DVec3::new(200.0, 0.0, 0.0);
        }

        // Far loaded computer player (dist = 1500, will be evicted when cooldown blocks).
        let far_ai = world.add_player("far_ai");
        {
            let p = world.players.get_mut(&far_ai).unwrap();
            p.kind = 8;
            p.vr_id = 20;
            p.flags = 1;
            p.pos = PositionId::at_node(3);
            p.transform[9] = 1500.0;
        }
        host.vehicle_exists_map.insert(VehicleId::new(20), true);
        // Flag4012 == false skips player 30 completely.
        let skipped_ai = world.add_player("skip_ai");
        {
            let p = world.players.get_mut(&skipped_ai).unwrap();
            p.kind = 2;
            p.vr_id = 30;
            p.pos = PositionId::at_node(1);
            p.world_pos = DVec3::new(210.0, 0.0, 0.0);
        }
        host.vehicle_flags_4012.insert(VehicleId::new(30), false);

        // Host way-point at 250 m with unloaded vehicle 40.
        host.way_points
            .push(Some(([250.0, 0.0, 0.0], Some(VehicleId::new(40)))));

        // 9-tick throttle: load_tick = 0 -> calls 1..=8 are skipped, 9th runs!
        world.globals.load_tick = 0;
        world.globals.load_radius = 150.0;
        for _ in 0..8 {
            world.load_entities(&mut host);
            assert_eq!(world.load_count, 0);
        }
        // On 9th call, load_entities executes and loads near_ai (10) & way_point (40).
        world.load_entities(&mut host);
        assert_eq!(world.load_count, 1);
        assert_eq!(world.globals.load_done, 1);
        assert_eq!(world.globals.load_radius, 150.0);
        assert!(host.loaded_vehicles.contains(&VehicleId::new(10)));
        assert!(host.loaded_vehicles.contains(&VehicleId::new(40)));
        assert!(!host.loaded_vehicles.contains(&VehicleId::new(30)));

        // Jam mode (`load_near = 1`): far loaded vehicle 20 (> 450 m, unlisted, not human's employee)
        // drops to weight 0.0 and gets released!
        world.globals.load_near = 1;
        world.globals.load_tick = 200;
        host.released_vehicles.clear();
        world.load_entities(&mut host);
        assert!(host.released_vehicles.contains(&VehicleId::new(20)));
    }

    #[test]
    fn all_20_periodic_and_4_one_shot_tasks_dispatch_cleanly() {
        let (mut world, mut host) = make_tick_world();
        let human = world.add_player("human");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.money = 10_000.0;
            h.pos = PositionId::at_node(0);
            h.transform[9] = 0.0;
            h.d752 = 5000.0;
            h.primary_vehicle = Some(new_driver_vehicle(2)); // share 900/(900+500) = 0.643 > 0.51
            // Add an already-expired order to test ExpirePlayerOrders.
            h.primary_vehicle
                .as_mut()
                .unwrap()
                .orders
                .push(PlayerOrder {
                    cargo_id: 0,
                    dest_town: 1,
                    src_town: 0,
                    pos: PositionId::at_node(0),
                    quantity: 10.0,
                    price: 500.0,
                    remaining_fraction: 1.0,
                    deadline: 100.0, // expired at now=200
                    created: 50.0,
                    route_duration: 50.0,
                    order_kind: 1,
                    route_cost: 200.0,
                    player_refs: Vec::new(),
                    ref_count: 0,
                    slot_a: -1,
                    slot_b: -1,
                    seen_flag: -1,
                });
        }
        world.emit_player_created_events(human, &mut host);

        // Add kind-2 trucker with skill_b = 0.0 (DamageCargo) + loaded & near camera (ChangeLanes).
        let ai_t = world.add_player("ai_trucker");
        {
            let p = world.players.get_mut(&ai_t).unwrap();
            p.kind = 2;
            p.place_id = 0;
            p.vr_id = 55;
            p.pos = PositionId::at_node(0);
            p.world_pos = DVec3::new(10.0, 0.0, 0.0);
            p.primary_vehicle = Some(new_driver_vehicle(0));
        }
        host.vehicle_exists_map.insert(VehicleId::new(55), true);

        // Add 3 slow players within 20 m to trigger DetectJams (`load_near = 1`).
        for i in 0..3 {
            let sp = world.add_player(format!("slow_{i}"));
            let p = world.players.get_mut(&sp).unwrap();
            p.kind = 8;
            p.vr_id = 60 + i;
            p.flags = 1;
            p.transform[9] = f64::from(i) * 5.0;
            p.vel = DVec3::ZERO;
            host.vehicle_exists_map
                .insert(VehicleId::new((60 + i) as u32), true);
        }

        // Add service > 1000 m from camera to trigger RecoverServices.
        world.services.push(Service {
            name: "svc0".to_owned(),
            pos: DVec3::new(2000.0, 0.0, 0.0),
            extra_ints: vec![1007],
            ..Service::default()
        });

        // Add obstacle for ObstaclesTask.
        world.obstacles.push(Obstacle {
            name: "obs0".to_owned(),
            switch: SwitchBinding {
                module_idx: Some(0),
                switch_name: "sw_o".to_owned(),
                value: false,
            },
            road_id: 2,
            pos: DVec3::new(1500.0, 0.0, 0.0),
            ..Obstacle::default()
        });

        // Add trailer present with expired order -> ExpirePresentOrders shifts counts [1]+1, [3]-1.
        let mut pr_veh = new_driver_vehicle(1);
        pr_veh.orders.push(PlayerOrder {
            cargo_id: 0,
            dest_town: 1,
            src_town: 0,
            pos: PositionId::at_node(1),
            quantity: 5.0,
            price: 100.0,
            remaining_fraction: 1.0,
            deadline: 100.0,
            created: 50.0,
            route_duration: 50.0,
            order_kind: 2,
            route_cost: 200.0,
            player_refs: Vec::new(),
            ref_count: 0,
            slot_a: -1,
            slot_b: -1,
            seen_flag: -1,
        });
        world.globals.present_counts[3] = 1;
        let _tr_pr = world.insert_present(Present {
            state_flags: 96,
            pos: DVec3::new(6000.0, 0.0, 0.0),
            created_time: -2000.0,
            active_flag: 1,
            vehicle: Some(pr_veh),
            ..Present::default()
        });

        // Add old parked present > 2000 m & > 900 s for ExpireParkedCars.
        world.globals.present_counts[4] = 1;
        let _old_park_pr = world.insert_present(Present {
            state_flags: 0x80,
            pos: DVec3::new(3000.0, 0.0, 0.0),
            created_time: -2000.0,
            trashbox_idx: 0,
            ..Present::default()
        });

        // Dispatch all 20 periodic tasks.
        let all_20 = [
            TaskKind::FormOrders,
            TaskKind::UpdateRating,
            TaskKind::UpdatePresents,
            TaskKind::UpdateGhosts,
            TaskKind::UpdateDealers,
            TaskKind::ObstaclesTask,
            TaskKind::UpdateAmbushes,
            TaskKind::ProvideRacesRegular,
            TaskKind::ProvideCompetitionRegular,
            TaskKind::UpdateCompanies,
            TaskKind::ExpirePlayerOrders,
            TaskKind::ExpirePresentOrders,
            TaskKind::DestroyStraySemitrailers,
            TaskKind::ExpireParkedCars,
            TaskKind::UpdateChasedCars,
            TaskKind::MarkAmbushes,
            TaskKind::DetectJams,
            TaskKind::RecoverServices,
            TaskKind::ChangeLanes,
            TaskKind::DamageCargo,
        ];
        for kind in all_20 {
            world.dispatch_task(kind, &mut host);
        }
        // Verify key side effects from periodic tasks.
        assert_eq!(world.globals.d710, STANDINGS_SECOND_THRESHOLD);
        assert!(world.globals.allow_kind7);
        assert!(host.apply_cargo_count >= 1);
        assert!(host.event_banners.iter().any(|&(id, _, _)| id == 8));
        assert_eq!(world.globals.present_counts[1], 1);
        assert_eq!(world.globals.present_counts[3], 0);
        assert_eq!(world.trashboxes[0].active_count, 0);
        assert_eq!(world.globals.load_near, 1);
        assert_eq!(host.service_sounds, vec![7]);
        assert_eq!(world.change_lanes_count, 1);

        // Dispatch all 4 one-shot tasks through run_next_due_task.
        let pick_pr = world.insert_present(Present {
            state_flags: 16,
            pos: DVec3::ZERO,
            ..Present::default()
        });
        world.players.get_mut(&human).unwrap().money = -200.0;
        world.players.get_mut(&human).unwrap().law.tail.d40 = 300.0;

        world.scheduler.clear();
        world.scheduler.push(ScheduledTask::one_shot(
            TaskKind::PickPresent {
                player: human,
                present_id: pick_pr,
            },
            100.0,
        ));
        world.scheduler.push(ScheduledTask::one_shot(
            TaskKind::Bankrupt { player: human },
            100.0,
        ));
        world.scheduler.push(ScheduledTask::one_shot(
            TaskKind::Bribe { player: human },
            100.0,
        ));
        world
            .scheduler
            .push(ScheduledTask::one_shot(TaskKind::forfeit(777.0), 100.0));

        for expected in [
            TaskKind::PickPresent {
                player: human,
                present_id: pick_pr,
            },
            TaskKind::Bankrupt { player: human },
            TaskKind::Bribe { player: human },
            TaskKind::forfeit(777.0),
        ] {
            world.scheduler.active = true;
            assert_eq!(world.run_next_due_task(&mut host), Some(expected));
        }
        // All 4 original tasks at due=100 are consumed; Bribe->clean_before_law deducted fine from
        // negative money and queued a follow-up Bankrupt task due at 208.0.
        world.scheduler.active = true;
        assert_eq!(world.run_next_due_task(&mut host), None);
        assert_eq!(world.scheduler.tasks.len(), 1);
        assert_eq!(
            world.scheduler.tasks[0].kind,
            TaskKind::Bankrupt { player: human }
        );
        assert_eq!(world.scheduler.tasks[0].due, 208.0);
        assert!(!world.presents.contains_key(&pick_pr));
        assert_ne!(world.players[&human].flags & 0x10000, 0);
        assert_eq!(world.players[&human].law.tail.d40, 0.0);
        assert!(
            host.event_banners
                .iter()
                .any(|&(id, v, _)| id == 6 && v == 777.0)
        );
    }

    fn build_integration_vfs() -> MemoryVfs {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir ENV");
        vfs.write(
            "ms.sch",
            b"((ORDER_EXPIRED . \"Expired %.0f\") \
               (YOU_ARE_0 . \"1st\") (YOU_ARE_1 . \"2nd\") \
               (YOU_CAME_0 . \"Won\") (YOU_CAME_1 . \"2nd\") \
               (EMPLOYEE_QUIT . \"Quit\") (EMPLOYEES_QUIT . \"All quit\") \
               (X_DAMAGED . \"Dmg %.0f\") (ORDER_LOST . \"Lost\") \
               (RACES_TO_TAKE_PLACE_IN . \"In %.0f\"))",
        )
        .expect("ms.sch");
        vfs.write("vd.sch", b"((TRUCK_1 . \"Truck 1\") (SEMI_1 . \"Semi 1\"))")
            .expect("vd.sch");
        vfs.write(
            "names.sch",
            b"((\"Ivan\" male trucker 1 1 (0.8 0.8)) \
               (\"Petr\" male trucker 2 2 (0.7 0.7)) \
               (\"Cop1\" male police 3 1 (0.9 0.9)) \
               (\"Maf1\" male mafia 4 1 (0.9 0.9)))",
        )
        .expect("names.sch");
        vfs.write(
            "merchandise.sch",
            b"((GOOD_0 0 10.0 5.0 (ignored 300.0 200.0 (normal) 1.0) 0.2 1 \"Good 0\"))",
        )
        .expect("merchandise.sch");
        vfs.write(
            "restable.sch",
            b"((ENGINE (\"Stock\" 1.0) (\"Turbo\" 1.5)))",
        )
        .expect("restable.sch");
        vfs.write(
            "evehicles.sch",
            b"((v TRUCK_1 \"TRK\" 0 lorry (trucker live dumb) 20000.0 40000.0 () 2) \
               (v SEMI_1 \"SEM\" 0 semitrailer (trucker) 10000.0 15000.0 () 2) \
               (v COP_1 \"COP\" 0 car (police) 12000.0 20000.0 () 5) \
               (v CAR_1 \"CAR\" 0 car (ghost) 8000.0 10000.0 () 8))",
        )
        .expect("evehicles.sch");
        vfs.write(
            "etrashboxes.sch",
            b"((tb_park \"m_p\" parked 1) (tb_fuel \"m_f\" fuel 1) \
               (tb_cont \"m_c\" container 1) (tb_rw \"m_r\" roadwork 1))",
        )
        .expect("etrashboxes.sch");
        vfs.write(
            "ENV/game.cnf",
            b"((playertypes (live 1 \"TRUCK_1\" 0) (aitruck 2 ()) (police 1 ()) (ghost 1 ())) \
               (startposition 0.0 0.0 0.0) \
               (forsale 0) (forsale_used 0) (forsale_stolen 0) (forhire 0) \
               (fuel 0) (containers 0) (semitrailers 0) (missions 0) (parkings 0) \
               (scenario normal))",
        )
        .expect("game.cnf");

        let way = build_way_bytes(
            "m0",
            "r0",
            &[
                ("node_store_0000", DVec3::new(0.0, 0.0, 0.0), 0),
                ("node_t1", DVec3::new(400.0, 0.0, 0.0), 0),
                ("node_t2", DVec3::new(800.0, 0.0, 0.0), 0),
            ],
            &[
                (
                    1.0,
                    1,
                    0,
                    &[DVec3::new(0.0, 0.0, 0.0), DVec3::new(400.0, 0.0, 0.0)],
                    &[12.0, 12.0],
                ),
                (
                    1.0,
                    1,
                    0,
                    &[DVec3::new(400.0, 0.0, 0.0), DVec3::new(800.0, 0.0, 0.0)],
                    &[12.0, 12.0],
                ),
            ],
        );
        vfs.write("ENV/m0.way", &way).expect("m0.way");
        vfs.write(
            "ENV/mod_m0.sch",
            b"((town t0 \"Town 0\" 0 ((node_store_0000 (unload)) (node_store_0000 ())) (GOOD_0)) \
               (town t1 \"Town 1\" 1 ((node_t1 (unload)) (node_t2 ())) (GOOD_0)))",
        )
        .expect("mod_m0.sch");
        vfs
    }

    fn make_integration_host() -> NullAiHost {
        let mut host = NullAiHost {
            game_time: 10.0,
            ai_event_return: 1,
            ..NullAiHost::new()
        };
        for (i, k) in ["TRK", "SEM", "COP", "CAR"].into_iter().enumerate() {
            host.car_types.insert(k.to_owned(), i);
            host.car_type_costs.insert(i, (20000.0, 500.0));
        }
        for (i, m) in ["m_p", "m_f", "m_c", "m_r"].into_iter().enumerate() {
            host.car_models.insert(m.to_owned(), i);
        }
        host
    }

    #[test]
    fn multi_tick_determinism_and_start_game_save_reload_tick_integration() {
        let vfs = build_integration_vfs();
        let cfg = StartGameSettings {
            traffic_scale: 1.0,
            human_vehicle_key: Some("TRUCK_1".to_owned()),
            driver_name: "IVAN".to_owned(),
            start_key: 1,
            jeep_mode: false,
        };

        // Run 1 & Run 2: completely independent worlds over identical VFS + host timeline.
        let run_once = || {
            let mut w = AiWorld::new();
            let mut h = make_integration_host();
            w.initialize(&vfs, "ENV", &mut h).expect("initialize");
            w.start_game(&vfs, None, 0, Some(&cfg), &mut h)
                .expect("start_game");
            for step in 1..=15 {
                h.game_time = 10.0 + f64::from(step) * 2.0;
                w.tick(&mut h);
            }
            (w, h)
        };

        let (mut w1, h1) = run_once();
        let (w2, h2) = run_once();

        assert!(!w1.players.is_empty());
        assert_eq!(w1.players, w2.players);
        assert_eq!(w1.presents, w2.presents);
        assert_eq!(w1.towns, w2.towns);
        assert_eq!(w1.world_rng, w2.world_rng);
        assert_eq!(w1.start_rng, w2.start_rng);
        assert_eq!(w1.globals, w2.globals);
        assert_eq!(w1.scheduler, w2.scheduler);
        assert_eq!(h1, h2);
        assert_eq!(w1.globals.last_police_time, 40.0);
        assert_eq!(w1.globals.last_speed_time, 40.0);

        // Save -> fresh AiWorld::initialize -> start_game(Some(&saved)) -> tick x 10.
        let saved_xai = w1.save_to_xai(&h1);
        let mut w3 = AiWorld::new();
        let mut h3 = make_integration_host();
        h3.game_time = 100.0;
        w3.initialize(&vfs, "ENV", &mut h3).expect("init reload");
        w3.start_game(&vfs, Some(&saved_xai), 0, Some(&cfg), &mut h3)
            .expect("reload start_game");
        assert_eq!(w3.players.len(), w1.players.len());
        // finalize_start_game draws 1 value from world_rng for ObstaclesTask's period,
        // so all other 54 slots of world_rng.table match w1 identically.
        let diff_slots = w3
            .world_rng
            .table
            .iter()
            .zip(w1.world_rng.table.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(diff_slots, 1);
        assert_eq!(w3.scheduler.tasks.len(), 20);

        for step in 1..=10 {
            h3.game_time = 100.0 + f64::from(step) * 2.0;
            w3.tick(&mut h3);
        }
        assert_eq!(w3.globals.last_police_time, 120.0);
        assert_eq!(w3.globals.last_speed_time, 120.0);
        assert!(w3.local_human_player().is_some());
    }

    #[test]
    fn review_fixes_hire_task_post_dismiss_boss_check_and_stale_hired_drivers() {
        let (mut world, mut host) = make_tick_world();
        // Force the release branch (`free_count <= 1`): all players in state 256.
        let human = world.add_player("human_boss");
        let emp = world.add_player("emp_driver");
        let sub = world.add_player("sub_driver");
        {
            let h = world.players.get_mut(&human).unwrap();
            h.kind = 1;
            h.state = 256;
            h.money = 50_000.0;
            h.primary_vehicle = Some(new_driver_vehicle(0));
            h.hired_drivers.push(crate::world::types::PlayerRef {
                name: Some("emp_driver".to_owned()),
                id: Some(emp),
            });
        }
        {
            // `Players_MinKey` selects a kind != 1 player with non-empty `hired_drivers`.
            let e = world.players.get_mut(&emp).unwrap();
            e.kind = 2;
            e.state = 256;
            e.money = 10.0;
            e.boss = crate::world::types::PlayerRef {
                name: Some("human_boss".to_owned()),
                id: Some(human),
            };
            e.hired_drivers.push(crate::world::types::PlayerRef {
                name: Some("sub_driver".to_owned()),
                id: Some(sub),
            });
            e.primary_vehicle = Some(new_driver_vehicle(0));
        }
        {
            let s = world.players.get_mut(&sub).unwrap();
            s.kind = 2;
            s.state = 256;
            s.boss = crate::world::types::PlayerRef {
                name: Some("emp_driver".to_owned()),
                id: Some(emp),
            };
        }

        // Normal dismissal clears `emp.boss` inside `player_give_back_cargo`, so retail's
        // post-call `boss` check does NOT emit `"EMPLOYEE_QUIT"`.
        world.hire_task(&mut host);
        assert!(world.players[&emp].boss.id.is_none());
        assert!(!host.hud_messages.iter().any(|m| m == "Quit"));

        // Stale / unresolved `hired_drivers` entries on the selected kind-2 boss must pop cleanly
        // without infinite-looping, preserving `money` and decrementing `i66c700`.
        world.globals.i66c700 = 3;
        {
            let e = world.players.get_mut(&emp).unwrap();
            e.money = 1.0;
            e.hired_drivers = vec![
                crate::world::types::PlayerRef {
                    name: Some("missing_unresolved".to_owned()),
                    id: None,
                },
                crate::world::types::PlayerRef {
                    name: Some("ghost_dead_id".to_owned()),
                    id: Some(PlayerId::new(9999)),
                },
            ];
        }
        world.hire_task(&mut host);
        assert!(world.players[&emp].hired_drivers.is_empty());
        assert_eq!(world.players[&emp].money, 1.0);
        assert_eq!(world.globals.i66c700, 2);
    }
}
