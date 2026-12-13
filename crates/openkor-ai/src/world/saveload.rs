//! Full `AiWorld` `XAI` save/load orchestration (`AI_SaveToStorage`,
//! `AI_LoadFromStorage`, `Load_RelinkPlayers`, `Load_FixPlayers`) layered over
//! [`crate::saveload::TotlStream`].

use openkor_math::DVec3;

use crate::host::{AiDiagnostic, AiHost};
use crate::ids::PlayerId;
use crate::saveload::{
    AmbushChunk, AmbushFlagsWire, GlobalsChunk, GlobalsTail, ObstacleChunk, PlayerBody,
    PlayerChunk, PlydSubchunk, PresentChunk, PresentHeaderWire, PresentSubchunk,
    RETAIL_GLBL_VERSION, RboxChunk, RoadChunk, SaveLoadError, SblkChunk, TotlSection, TotlStream,
    TownChunk, TownNodeWire, is_non_empty_player_ref, rebase_time,
};
use crate::world::AiWorld;
use crate::world::types::{DriverVehicle, OrderTemplateNode, PlayerRef, Present};

const INCOMPATIBLE_SAVE_MSG: &str =
    "This game was saved by an older, incompatible version of the program";

impl AiWorld {
    /// Serializes the entire AI world into a retail `TOTL` (`XAI`) byte stream
    /// (`AI_SaveToStorage`).
    #[must_use]
    pub fn save_to_xai(&mut self, host: &dyn AiHost) -> Vec<u8> {
        self.globals.saved_now = host.game_time();
        let stream = self.build_totl_stream();
        stream.encode()
    }

    /// Builds the structured [`TotlStream`] snapshot of the current world state.
    #[must_use]
    pub fn build_totl_stream(&self) -> TotlStream {
        let lookup_name = |pid: PlayerId| self.players.get(&pid).map(|p| p.name.clone());

        let glbl = GlobalsChunk {
            version: RETAIL_GLBL_VERSION,
            way_crc: self.way_crc,
            saved_now: self.globals.saved_now,
            d0f0: self.globals.last_speed_time,
            d0f8: self.globals.last_police_time,
            d100: self.globals.last_human_load_time,
            d6d8: self.globals.d6d8,
            d190: self.globals.d190,
            d198: self.globals.start_time,
            d170: self.globals.next_race_time,
            rng_table: self.world_rng.table,
            reserved_rng_pad: 0,
            ids_a: self.globals.kind_ids_a.clone(),
            i158: self.globals.i158,
            d6a0: self.globals.d6a0,
            i164: self.globals.i164,
            b168: self.globals.b168,
            i6e0: self.globals.i6e0,
            ids_b: self.globals.logo_flags.clone(),
            d6f8: self.globals.d6f8,
            d710: self.globals.d710,
            tail: GlobalsTail::Full {
                i15c: self.globals.i15c,
                i160: self.globals.i160,
                d108: self.globals.obstacle_next_time,
            },
        };

        let mut players_chunks = Vec::with_capacity(self.players.len());
        for pl in self.players.values() {
            players_chunks.push(self.build_player_chunk(pl));
        }

        let mut town_chunks = Vec::with_capacity(self.towns.len());
        for town in &self.towns {
            let mut nodes = Vec::new();
            for (idx, entry) in town.entries.iter().enumerate() {
                if let Some(n0) = &entry.slot0 {
                    nodes.push(TownNodeWire {
                        entry_index: idx as i32,
                        node: n0.to_wire(),
                    });
                }
                if let Some(n1) = &entry.slot1 {
                    nodes.push(TownNodeWire {
                        entry_index: idx as i32,
                        node: n1.to_wire(),
                    });
                }
            }
            town_chunks.push(TownChunk {
                name: if town.name.is_empty() {
                    None
                } else {
                    Some(town.name.clone())
                },
                nodes,
            });
        }

        let mut present_chunks = Vec::with_capacity(self.presents.len());
        for pr in self.presents.values() {
            let header = PresentHeaderWire {
                f8: pr.state_flags,
                f12: pr.aux_f12,
                f16: pr.aux_f16,
                f24: pr.node_id as u32,
                f0: pr.category_flags,
                pos: [pr.pos.x, pr.pos.y, pr.pos.z],
                road_pos: pr.road_pos,
                time96: pr.created_time,
                flag104: pr.active_flag,
                f108: pr.trashbox_idx as u32,
            };
            let mut subchunks = Vec::new();
            if let Some(ord) = &pr.order_node {
                subchunks.push(PresentSubchunk::Ordr(ord.to_wire()));
            }
            if let Some(veh) = &pr.vehicle {
                subchunks.push(PresentSubchunk::Vhcl(veh.to_wire(lookup_name)));
            }
            present_chunks.push(PresentChunk { header, subchunks });
        }

        let mut road_chunks = Vec::with_capacity(self.road_net.edges.len());
        for (idx, edge) in self.road_net.edges.iter().enumerate() {
            let name = self.edge_names.get(idx).filter(|n| !n.is_empty()).cloned();
            road_chunks.push(RoadChunk {
                name,
                flags: edge.flags,
            });
        }

        let mut ambush_chunks = Vec::with_capacity(self.ambushes.len());
        for am in &self.ambushes {
            let player_name = am.assigned_player.id.and_then(lookup_name);
            ambush_chunks.push(AmbushChunk {
                name: if am.name.is_empty() {
                    None
                } else {
                    Some(am.name.clone())
                },
                flags: AmbushFlagsWire {
                    f240: am.active_flag,
                    f28: u8::from(am.switch.value),
                },
                player_name,
            });
        }

        let mut obstacle_chunks = Vec::with_capacity(self.obstacles.len());
        for ob in &self.obstacles {
            obstacle_chunks.push(ObstacleChunk {
                name: if ob.name.is_empty() {
                    None
                } else {
                    Some(ob.name.clone())
                },
                active: u8::from(ob.switch.value),
            });
        }

        TotlStream {
            sections: vec![
                TotlSection::Glbl(Box::new(glbl)),
                TotlSection::Plrs(players_chunks),
                TotlSection::Twns(town_chunks),
                TotlSection::Prss(present_chunks),
                TotlSection::Rddd(road_chunks),
                TotlSection::Ambs(ambush_chunks),
                TotlSection::Obss(obstacle_chunks),
            ],
        }
    }

    /// Loads an `XAI` save stream into this [`AiWorld`], rebasing timestamps to `host.game_time()`,
    /// applying all chunks, and running `resolve_player_refs`, `relink_players`, and `fix_players`
    /// (`AI_LoadFromStorage`).
    pub fn load_from_xai(
        &mut self,
        bytes: &[u8],
        host: &mut dyn AiHost,
    ) -> Result<(), SaveLoadError> {
        let stream = TotlStream::decode(bytes)?;
        self.apply_totl_stream(stream, host);
        self.resolve_player_refs(host);
        self.relink_players(host);
        self.fix_players(host);
        Ok(())
    }

    fn apply_totl_stream(&mut self, stream: TotlStream, host: &mut dyn AiHost) {
        for section in stream.sections {
            match section {
                TotlSection::Glbl(glbl) => self.apply_glbl(*glbl, host),
                TotlSection::Plrs(chunks) => {
                    for chunk in chunks {
                        self.apply_player_chunk(chunk, host);
                    }
                }
                TotlSection::Twns(chunks) => {
                    for chunk in chunks {
                        self.apply_town_chunk(chunk, host);
                    }
                }
                TotlSection::Prss(chunks) => {
                    for chunk in chunks {
                        self.apply_present_chunk(chunk, host);
                    }
                }
                TotlSection::Rddd(chunks) => {
                    for chunk in chunks {
                        self.apply_road_chunk(chunk, host);
                    }
                }
                TotlSection::Ambs(chunks) => {
                    for chunk in chunks {
                        self.apply_ambush_chunk(chunk, host);
                    }
                }
                TotlSection::Obss(chunks) => {
                    for chunk in chunks {
                        self.apply_obstacle_chunk(chunk, host);
                    }
                }
            }
        }
    }

    fn apply_glbl(&mut self, mut glbl: GlobalsChunk, host: &mut dyn AiHost) {
        self.globals.last_glbl_version = glbl.version;
        if glbl.version != RETAIL_GLBL_VERSION {
            host.on_diagnostic(AiDiagnostic::new(0, 100, 92, INCOMPATIBLE_SAVE_MSG, "", ""));
        }
        if glbl.way_crc != self.way_crc {
            host.on_diagnostic(AiDiagnostic::new(
                1,
                100,
                104,
                INCOMPATIBLE_SAVE_MSG,
                "",
                "",
            ));
        }
        self.globals.saved_now = glbl.saved_now;
        glbl.rebase_times(host.game_time());

        self.globals.last_speed_time = glbl.d0f0;
        self.globals.last_police_time = glbl.d0f8;
        self.globals.last_human_load_time = glbl.d100;
        self.globals.d6d8 = glbl.d6d8;
        self.globals.d190 = glbl.d190;
        self.globals.start_time = glbl.d198;
        self.globals.next_race_time = glbl.d170;
        // Retail Ai_LoadGlobals restores world_rng.table[0..55] only, leaving index1/index2 intact!
        self.world_rng.table = glbl.rng_table;
        self.globals.kind_ids_a = glbl.ids_a;
        self.globals.i158 = glbl.i158;
        self.globals.d6a0 = glbl.d6a0;
        self.globals.i164 = glbl.i164;
        self.globals.b168 = glbl.b168;
        self.globals.i6e0 = glbl.i6e0;
        self.globals.logo_flags = glbl.ids_b;
        self.globals.d6f8 = glbl.d6f8;
        self.globals.d710 = glbl.d710;

        match glbl.tail {
            GlobalsTail::None => {}
            GlobalsTail::I15c(i15c) => {
                self.globals.i15c = i15c;
            }
            GlobalsTail::I15cI160(i15c, i160) => {
                self.globals.i15c = i15c;
                self.globals.i160 = i160;
            }
            GlobalsTail::Full { i15c, i160, d108 } => {
                self.globals.i15c = i15c;
                self.globals.i160 = i160;
                self.globals.obstacle_next_time = d108;
            }
        }
    }

    /// Encodes `pl` as a full `PLYD` [`PlayerChunk`] (`Player_Save` / `Player_SaveRecord`).
    pub(crate) fn build_player_chunk(&self, pl: &crate::world::types::Player) -> PlayerChunk {
        let lookup_name = |pid: PlayerId| self.players.get(&pid).map(|p| p.name.clone());
        let mut subchunks = Vec::with_capacity(5);
        if let Some(pveh) = &pl.primary_vehicle {
            subchunks.push(PlydSubchunk::Pveh(pveh.to_wire(lookup_name)));
        }
        if let Some(sveh) = &pl.trailer_vehicle {
            subchunks.push(PlydSubchunk::Sveh(sveh.to_wire(lookup_name)));
        }
        subchunks.push(PlydSubchunk::Dsst(pl.route_targets.clone()));

        let vec152: Vec<Option<String>> = pl
            .hired_drivers
            .iter()
            .map(|r| r.id.and_then(lookup_name))
            .collect();
        let boss_name = pl.boss.id.and_then(lookup_name);

        // Deviation DEV-025: persist `1.0` in `reserved24[0..8]` when `licence_movie_shown` is
        // true and `licences` is empty (e.g. a continued legacy retail save whose licences later
        // expired or were spent), while leaving untouched retail saves byte-identical.
        let mut reserved24 = pl.reserved24;
        if pl.licence_movie_shown && pl.licences.is_empty() {
            reserved24[..8].copy_from_slice(&1.0_f64.to_le_bytes());
        }

        let sblk = SblkChunk {
            dw84: pl.kind as u32,
            dw88: pl.flags,
            dw92: pl.state as u32,
            d104: pl.deal_time,
            pos32: pl.pos,
            vr_id: pl.vr_id,
            dw112: pl.parking_id as u32,
            dw116: pl.parking_slot as u32,
            dw120: pl.aux_dw120,
            dw124: pl.aux_dw124,
            d128: pl.money,
            gilt: pl.law,
            display_name: pl.display_name.clone(),
            reserved24,
            d280: pl.d280,
            d288: pl.d288,
            d296: pl.d296,
            data304: [pl.world_pos.x, pl.world_pos.y, pl.world_pos.z],
            d328: pl.target_speed,
            b488_first: pl.listed_flag,
            d496: pl.d496,
            b504_first: pl.flag_504,
            dw712: pl.dw712,
            dw720: pl.dw720,
            waypoints16: pl.hops.clone(),
            dw716: pl.dw716,
            d784_first: pl.d784,
            d800_first: pl.d800,
            vec136: pl.licences.clone(),
            dw148: pl.logo_idx as u32,
            vec152,
            boss_name,
            d184: pl.hired_rate,
            filter368: [
                pl.filter368.c0,
                pl.filter368.c1,
                pl.filter368.c2,
                pl.filter368.y1,
                pl.filter368.y2,
            ],
            b488_second: pl.listed_flag,
            b504_second: pl.flag_504,
            b505: pl.flag_505,
            dw516: pl.dw516,
            dw520: pl.dw520,
            dw528: pl.dw528,
            d536: pl.d536,
            mat544: pl.transform,
            vec640: pl.alt_hops.clone(),
            dw652: pl.dw652,
            filter728: [pl.filter728.gain, pl.filter728.keep, pl.filter728.value],
            d752: pl.d752,
            d760: pl.rating,
            b776: pl.b776,
            b777: pl.b777,
            d784_second: pl.d784,
            d800_second: pl.d800,
            pos808: pl.last_valid_pos,
            d856: pl.d856,
            place_id: pl.place_id,
        };
        subchunks.push(PlydSubchunk::Sblk(Box::new(sblk)));
        subchunks.push(PlydSubchunk::Rbox(RboxChunk {
            box888: pl.bounds_box,
            dw936: pl.bounds_road_id as u32,
        }));

        PlayerChunk {
            name: pl.name.clone(),
            recovered_legacy_name: pl.recovered_legacy_name,
            body: PlayerBody::Plyd(subchunks),
        }
    }

    /// Applies a decoded [`PlayerBody`] (`PLYD` or `PLYX`) onto an existing player `pid` in place
    /// without rebasing timestamps or re-registering counts (`Player_Load`).
    pub(crate) fn apply_player_body(
        &mut self,
        pid: PlayerId,
        body: PlayerBody,
        host: &mut dyn AiHost,
    ) {
        match body {
            PlayerBody::Plyd(subchunks) => {
                for sub in subchunks {
                    match sub {
                        PlydSubchunk::Pveh(drv) => {
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.primary_vehicle = Some(DriverVehicle::from_wire(drv));
                            }
                        }
                        PlydSubchunk::Sveh(drv) => {
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.trailer_vehicle = Some(DriverVehicle::from_wire(drv));
                            }
                        }
                        PlydSubchunk::Dsst(routes) => {
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.route_targets = routes;
                            }
                        }
                        PlydSubchunk::Nblk(nblk) => {
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.kind = nblk.dw84 as i32;
                                pl.flags = nblk.dw88;
                                pl.state = nblk.dw92 as i32;
                            }
                            self.set_player_position(pid, nblk.pos32, host);
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.target_speed = f64::from(nblk.d328);
                                pl.d496 = f64::from(nblk.d496);
                                pl.flag_504 = nblk.b504;
                                pl.dw712 = nblk.dw712;
                                pl.dw720 = nblk.dw720;
                                pl.hops = nblk.waypoints16;
                                pl.dw716 = nblk.dw716;
                                pl.d784 = f64::from(nblk.d784);
                                pl.d800 = f64::from(nblk.d800);
                            }
                        }
                        PlydSubchunk::Sblk(sblk) => {
                            let sblk = *sblk;
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.kind = sblk.dw84 as i32;
                                pl.flags = sblk.dw88;
                                pl.state = sblk.dw92 as i32;
                                pl.deal_time = sblk.d104;
                            }
                            self.set_player_position(pid, sblk.pos32, host);
                            self.set_player_vr_id(pid, sblk.vr_id, host);

                            let place_id = sblk.place_id;
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.parking_id = sblk.dw112 as i32;
                                pl.parking_slot = sblk.dw116 as i32;
                                pl.aux_dw120 = sblk.dw120;
                                pl.aux_dw124 = sblk.dw124;
                                pl.money = sblk.d128;
                                pl.law = sblk.gilt;
                                pl.display_name = sblk.display_name;
                                pl.reserved24 = sblk.reserved24;
                                pl.d280 = sblk.d280;
                                pl.d288 = sblk.d288;
                                pl.d296 = sblk.d296;
                                pl.world_pos =
                                    DVec3::new(sblk.data304[0], sblk.data304[1], sblk.data304[2]);
                                pl.target_speed = sblk.d328;
                                pl.d496 = sblk.d496;
                                pl.dw712 = sblk.dw712;
                                pl.dw720 = sblk.dw720;
                                pl.hops = sblk.waypoints16;
                                pl.dw716 = sblk.dw716;
                                pl.licences = sblk.vec136;
                                // Deviation DEV-025: 1.0 = shown, -1.0 = not shown, 0.0 (legacy
                                // retail save) = infer shown when the player already holds licences.
                                let movie_mark = f64::from_le_bytes([
                                    sblk.reserved24[0],
                                    sblk.reserved24[1],
                                    sblk.reserved24[2],
                                    sblk.reserved24[3],
                                    sblk.reserved24[4],
                                    sblk.reserved24[5],
                                    sblk.reserved24[6],
                                    sblk.reserved24[7],
                                ]);
                                pl.licence_movie_shown = movie_mark > 0.0
                                    || (movie_mark == 0.0 && !pl.licences.is_empty());
                                pl.logo_idx = sblk.dw148 as i32;
                                pl.hired_drivers = sblk
                                    .vec152
                                    .into_iter()
                                    .filter(|n| is_non_empty_player_ref(n.as_deref()))
                                    .map(PlayerRef::from_name)
                                    .collect();
                                pl.boss = PlayerRef::from_name(sblk.boss_name);
                                pl.hired_rate = sblk.d184;
                                pl.filter368.c0 = sblk.filter368[0];
                                pl.filter368.c1 = sblk.filter368[1];
                                pl.filter368.c2 = sblk.filter368[2];
                                pl.filter368.y1 = sblk.filter368[3];
                                pl.filter368.y2 = sblk.filter368[4];
                                pl.listed_flag = sblk.b488_second;
                                pl.flag_504 = sblk.b504_second;
                                pl.flag_505 = sblk.b505;
                                pl.dw516 = sblk.dw516;
                                pl.dw520 = sblk.dw520;
                                pl.dw528 = sblk.dw528;
                                pl.d536 = sblk.d536;
                                pl.transform = sblk.mat544;
                                pl.alt_hops = sblk.vec640;
                                pl.dw652 = sblk.dw652;
                                pl.filter728.gain = sblk.filter728[0];
                                pl.filter728.keep = sblk.filter728[1];
                                pl.filter728.value = sblk.filter728[2];
                                pl.d752 = sblk.d752;
                                pl.rating = sblk.d760;
                                pl.b776 = sblk.b776;
                                pl.b777 = sblk.b777;
                                pl.d784 = sblk.d784_second;
                                pl.d800 = sblk.d800_second;
                                pl.last_valid_pos = sblk.pos808;
                                pl.d856 = sblk.d856;
                            }
                            self.set_player_place(pid, place_id);
                        }
                        PlydSubchunk::Rbox(rbox) => {
                            if let Some(pl) = self.players.get_mut(&pid) {
                                pl.bounds_box = rbox.box888;
                                pl.bounds_road_id = rbox.dw936 as i32;
                            }
                        }
                    }
                }
            }
            PlayerBody::Plyx(wire) => {
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.flags = wire.i88 as u32;
                    pl.pos = wire.position();
                    pl.target_speed = f64::from(wire.d328);
                    pl.d496 = f64::from(wire.d496);
                    pl.flag_504 = u8::from(wire.b504 != 0);
                    pl.dw720 = u32::from(wire.b720);
                    pl.dw716 = u32::from(wire.b716);
                }
            }
        }
    }

    fn apply_player_chunk(&mut self, chunk: PlayerChunk, host: &mut dyn AiHost) {
        let pid = self.add_player(chunk.name);
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.recovered_legacy_name = chunk.recovered_legacy_name;
        }
        self.apply_player_body(pid, chunk.body, host);

        // Retail Load_Player rebasing: d784, d104, vec136, and both vehicles' order timestamps.
        let now = host.game_time();
        let saved_now = self.globals.saved_now;
        if let Some(pl) = self.players.get_mut(&pid) {
            pl.d784 = rebase_time(pl.d784, now, saved_now);
            pl.deal_time = rebase_time(pl.deal_time, now, saved_now);
            for t in &mut pl.licences {
                *t = rebase_time(*t, now, saved_now);
            }
            for veh in [&mut pl.primary_vehicle, &mut pl.trailer_vehicle]
                .into_iter()
                .flatten()
            {
                for ord in &mut veh.orders {
                    ord.deadline = rebase_time(ord.deadline, now, saved_now);
                    ord.created = rebase_time(ord.created, now, saved_now);
                }
            }
        }

        self.register_player(pid);
    }

    fn apply_town_chunk(&mut self, chunk: TownChunk, host: &mut dyn AiHost) {
        let name = chunk.name.as_deref().unwrap_or("");
        let Some(town_idx) = self.towns.iter().position(|t| t.name == name) else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                244,
                "Can not find town",
                name,
                "",
            ));
            return;
        };

        let now = host.game_time();
        let saved_now = self.globals.saved_now;
        let town = &mut self.towns[town_idx];
        for tw in chunk.nodes {
            if tw.node.f0 == 0xFFFF_FFFF {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    200,
                    256,
                    "Internal error 05381",
                    "",
                    "",
                ));
                host.on_sys_log("additional: ", tw.node.f8 as i32);
                host.on_sys_log("additional: ", tw.node.f4 as i32);
            }
            if tw.entry_index < 0 {
                continue;
            }
            let Some(entry) = town.entries.get_mut(tw.entry_index as usize) else {
                continue;
            };
            let mut node = OrderTemplateNode::from_wire(tw.node);
            node.timestamp = rebase_time(node.timestamp, now, saved_now);
            if entry.slot0.is_none() {
                entry.slot0 = Some(node);
            } else {
                entry.slot1 = Some(node);
            }
        }
    }

    fn apply_present_chunk(&mut self, mut chunk: PresentChunk, host: &mut dyn AiHost) {
        chunk.rebase_times(host.game_time(), self.globals.saved_now);
        let hdr = chunk.header;
        let mut present = Present {
            id: 0,
            category_flags: hdr.f0,
            state_flags: hdr.f8,
            aux_f12: hdr.f12,
            aux_f16: hdr.f16,
            node_id: hdr.f24 as i32,
            pos: DVec3::new(hdr.pos[0], hdr.pos[1], hdr.pos[2]),
            road_pos: hdr.road_pos,
            created_time: hdr.time96,
            active_flag: hdr.flag104,
            trashbox_idx: hdr.f108 as i32,
            order_node: None,
            vehicle: None,
        };
        for sub in chunk.subchunks {
            match sub {
                PresentSubchunk::Ordr(ord) => {
                    present.order_node = Some(OrderTemplateNode::from_wire(ord));
                }
                PresentSubchunk::Vhcl(drv) => {
                    present.vehicle = Some(DriverVehicle::from_wire(drv));
                }
            }
        }
        let pid = self.insert_present(present);
        host.on_present_changed(self, pid, true);
    }

    fn apply_road_chunk(&mut self, chunk: RoadChunk, host: &mut dyn AiHost) {
        let name = chunk.name.as_deref().unwrap_or("");
        if let Some(idx) = self.edge_names.iter().position(|n| n == name) {
            self.road_net.set_edge_flags(idx as i32, chunk.flags);
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                418,
                "Can not find road",
                name,
                "",
            ));
        }
    }

    fn apply_ambush_chunk(&mut self, chunk: AmbushChunk, host: &mut dyn AiHost) {
        let name = chunk.name.as_deref().unwrap_or("");
        if let Some(am) = self.ambushes.iter_mut().find(|a| a.name == name) {
            am.active_flag = chunk.flags.f240;
            am.switch.value = chunk.flags.f28 != 0;
            am.assigned_player = PlayerRef::from_name(chunk.player_name);
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                464,
                "Can not find ambush",
                name,
                "",
            ));
        }
    }

    fn apply_obstacle_chunk(&mut self, chunk: ObstacleChunk, host: &mut dyn AiHost) {
        let name = chunk.name.as_deref().unwrap_or("");
        if let Some(idx) = self.obstacles.iter().position(|o| o.name == name) {
            self.obstacles[idx].switch.value = chunk.active != 0;
            Self::apply_switch(&self.modules, &self.obstacles[idx].switch, host);
        } else {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                503,
                "Can not find obstacle",
                name,
                "",
            ));
        }
    }

    /// Resolves all serialized player name references in exact retail order:
    /// `players` -> `presents` -> `ambushes` (`Players_Each4776b0`, `Routes_Each477600`,
    /// `Ambushes_Each477600`).
    pub fn resolve_player_refs(&mut self, host: &mut dyn AiHost) {
        let mut by_name = std::collections::BTreeMap::new();
        for (&pid, pl) in &self.players {
            by_name.entry(pl.name.clone()).or_insert(pid);
        }

        let resolve_one = |r: &mut PlayerRef, host: &mut dyn AiHost| {
            let Some(name) = r.name.take() else {
                r.id = None;
                return;
            };
            if !is_non_empty_player_ref(Some(&name)) {
                r.id = None;
                return;
            }
            if let Some(&pid) = by_name.get(&name) {
                r.id = Some(pid);
            } else {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    256,
                    1640,
                    "Player not found: ",
                    &name,
                    "",
                ));
                r.id = None;
            }
        };

        for pl in self.players.values_mut() {
            for r in &mut pl.hired_drivers {
                resolve_one(r, host);
            }
            resolve_one(&mut pl.boss, host);
            for veh in [&mut pl.primary_vehicle, &mut pl.trailer_vehicle]
                .into_iter()
                .flatten()
            {
                for ord in &mut veh.orders {
                    for r in &mut ord.player_refs {
                        resolve_one(r, host);
                    }
                }
            }
        }

        for pr in self.presents.values_mut() {
            if let Some(veh) = &mut pr.vehicle {
                for ord in &mut veh.orders {
                    for r in &mut ord.player_refs {
                        resolve_one(r, host);
                    }
                }
            }
        }

        for am in &mut self.ambushes {
            resolve_one(&mut am.assigned_player, host);
        }
    }

    fn relink_slot(
        &mut self,
        player_id: PlayerId,
        line: i32,
        flag: u32,
        host: &mut dyn AiHost,
    ) -> Option<u32> {
        let (parking_id, slot_idx) = self
            .players
            .get(&player_id)
            .map(|p| (p.parking_id, p.parking_slot))?;
        if parking_id == -1 {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                line,
                "Internal error 9534",
                "",
                "",
            ));
        }
        if parking_id < 0 || (parking_id as usize) >= self.parkings.len() {
            host.on_diagnostic(AiDiagnostic::new(
                33,
                100,
                line + 1,
                "Invalid id",
                "ParkingId",
                format!("({parking_id})"),
            ));
            return None;
        }
        let pk = &mut self.parkings[parking_id as usize];
        pk.occupied_count += 1;
        if slot_idx < 0 || (slot_idx as usize) >= pk.slots.len() {
            host.on_diagnostic(AiDiagnostic::new(
                0,
                256,
                line + 3,
                "Internal error 9535",
                "",
                "",
            ));
            return None;
        }
        let slot = &mut pk.slots[slot_idx as usize];
        slot.occupant = Some(player_id);
        slot.flags |= flag;
        Some(slot.flags)
    }

    /// Relinks loaded players to parking slots, market classes, retired/listed queues, and
    /// recomputes present category counters and road node bit `16` (`Load_RelinkPlayers`).
    pub fn relink_players(&mut self, host: &mut dyn AiHost) {
        for mc in &mut self.globals.market_classes {
            mc.parked_count = 0;
        }
        self.globals.dealers_parked = 0;
        self.globals.active_hired_bosses = 0;

        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let (listed_flag, state, has_hired) = {
                let pl = &self.players[&pid];
                (pl.listed_flag, pl.state, !pl.hired_drivers.is_empty())
            };
            if listed_flag != 0 {
                self.mark_player_listed(pid);
            }
            if state == 256
                && let Some(slot_flags) = self.relink_slot(pid, 653, 1, host)
            {
                let cls = if (slot_flags & 8) != 0 {
                    2
                } else if (slot_flags & 32) != 0 {
                    1
                } else {
                    0
                };
                if let Some(pl) = self.players.get_mut(&pid) {
                    pl.market_class = Some(cls);
                }
                self.globals.market_classes[cls].parked_count += 1;
            }
            if state == 257 {
                self.globals.dealers_parked += 1;
                let _ = self.relink_slot(pid, 676, 2, host);
            }
            if state == 5 {
                self.retire_player(pid);
            }
            if has_hired {
                self.globals.active_hired_bosses += 1;
            }
        }

        self.globals.present_counts = [0; 5];
        for pr in self.presents.values() {
            if pr.node_id >= 0
                && let Some(rn) = self.road_net.nodes.get_mut(pr.node_id as usize)
            {
                rn.flags |= 16;
            }
            match pr.category_flags & 240 {
                16 => self.globals.present_counts[0] += 1,
                32 => self.globals.present_counts[1] += 1,
                64 => self.globals.present_counts[2] += 1,
                96 => self.globals.present_counts[3] += 1,
                128 => self.globals.present_counts[4] += 1,
                _ => {}
            }
        }
    }

    /// Re-registers every loaded player via `ai_player_event(pid, 1, 0)` and `(pid, 9, 0)`
    /// unless `b792` is already set (`Load_FixPlayers`).
    pub fn fix_players(&mut self, host: &mut dyn AiHost) {
        let pids: Vec<PlayerId> = self.players.keys().copied().collect();
        for pid in pids {
            let already = self.players.get(&pid).is_some_and(|p| p.b792);
            if !already {
                let _ = self.ai_player_event(pid, 1, 0, host);
                let _ = self.ai_player_event(pid, 9, 0, host);
            } else {
                host.on_diagnostic(AiDiagnostic::new(
                    0,
                    100,
                    741,
                    "Internal error 08457",
                    "",
                    "",
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use openkor_formats::cfbf::{CfbfStorage, OpenMode};
    use openkor_road::{RoadEdgeGeom, RoadNodeGeom};

    use super::*;
    use crate::host::NullAiHost;
    use crate::world::types::{
        Ambush, ModuleRecord, Obstacle, Parking, ParkingSlot, SwitchBinding, Town, TownEntry,
        VehicleDescr,
    };

    /// Scaffolds an `AiWorld` matching the exact entity names, counts, and `way_crc` referenced
    /// by a decoded retail `TotlStream` so `load_from_xai` resolves every chunk without missing-entity errors.
    fn scaffold_world_for_stream(stream: &TotlStream) -> AiWorld {
        let mut world = AiWorld::new();
        world.modules.push(ModuleRecord {
            name: "test_mod".to_owned(),
            index: 0,
            total_len: 0.0,
        });

        let mut max_parking: i32 = -1;
        let mut max_slot_per_parking: std::collections::BTreeMap<i32, i32> =
            std::collections::BTreeMap::new();
        let mut max_node: i32 = -1;
        let mut max_place: i32 = -1;
        let mut max_veh: i32 = -1;

        for section in &stream.sections {
            match section {
                TotlSection::Glbl(g) => {
                    world.way_crc = g.way_crc;
                }
                TotlSection::Rddd(roads) => {
                    for (i, r) in roads.iter().enumerate() {
                        world.road_net.edges.push(RoadEdgeGeom {
                            id: i as i32,
                            ..RoadEdgeGeom::default()
                        });
                        world.edge_names.push(r.name.clone().unwrap_or_default());
                    }
                }
                TotlSection::Twns(towns) => {
                    for t in towns {
                        let max_entry = t.nodes.iter().map(|n| n.entry_index).max().unwrap_or(-1);
                        let count = if max_entry >= 0 {
                            (max_entry + 1) as usize
                        } else {
                            0
                        };
                        world.towns.push(Town {
                            name: t.name.clone().unwrap_or_default(),
                            entries: vec![TownEntry::default(); count],
                            ..Town::default()
                        });
                    }
                }
                TotlSection::Ambs(ambs) => {
                    for a in ambs {
                        world.ambushes.push(Ambush {
                            name: a.name.clone().unwrap_or_default(),
                            ..Ambush::default()
                        });
                    }
                }
                TotlSection::Obss(obss) => {
                    for o in obss {
                        world.obstacles.push(Obstacle {
                            name: o.name.clone().unwrap_or_default(),
                            switch: SwitchBinding {
                                module_idx: Some(0),
                                switch_name: format!("sw_{}", o.name.as_deref().unwrap_or("")),
                                value: false,
                            },
                            ..Obstacle::default()
                        });
                    }
                }
                TotlSection::Prss(prss) => {
                    for p in prss {
                        max_node = max_node.max(p.header.f24 as i32);
                    }
                }
                TotlSection::Plrs(plrs) => {
                    for p in plrs {
                        if let PlayerBody::Plyd(subs) = &p.body {
                            for sub in subs {
                                match sub {
                                    PlydSubchunk::Sblk(s) => {
                                        let pk = s.dw112 as i32;
                                        let sl = s.dw116 as i32;
                                        if matches!(s.dw92, 256 | 257) && pk >= 0 {
                                            max_parking = max_parking.max(pk);
                                            let e = max_slot_per_parking.entry(pk).or_insert(-1);
                                            *e = (*e).max(sl);
                                        }
                                        max_node = max_node.max(s.pos32.node);
                                        max_place = max_place.max(s.place_id);
                                    }
                                    PlydSubchunk::Pveh(v) | PlydSubchunk::Sveh(v) => {
                                        max_veh = max_veh.max(v.vehicle_b as i32);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }

        if max_node >= 0 {
            world
                .road_net
                .nodes
                .resize_with((max_node + 1) as usize, RoadNodeGeom::default);
        }
        if max_parking >= 0 {
            for pk_idx in 0..=max_parking {
                let slot_n = max_slot_per_parking
                    .get(&pk_idx)
                    .copied()
                    .map_or(0, |m| if m >= 0 { (m + 1) as usize } else { 0 });
                world.parkings.push(Parking {
                    name: format!("pk_{pk_idx}"),
                    slots: vec![ParkingSlot::default(); slot_n],
                    ..Parking::default()
                });
            }
        }
        if max_place >= 0 {
            world
                .names
                .resize_with((max_place + 1) as usize, Default::default);
        }
        if max_veh >= 0 {
            world
                .vehicles
                .resize_with((max_veh + 1) as usize, VehicleDescr::default);
        }

        world
    }

    #[test]
    fn retail_driver_pl1_all_xai_streams_roundtrip_through_ai_world() {
        let Some(game_dir) = std::env::var_os("OPENKOR_GAME_DIR") else {
            return;
        };
        let fixture = PathBuf::from(&game_dir).join("DRIVER.pl1");
        let Ok(bytes) = std::fs::read(&fixture) else {
            return;
        };
        let root = CfbfStorage::from_bytes(&bytes, OpenMode::Read).expect("open DRIVER.pl1 CFBF");
        let games = root
            .open_sub("listofgames", OpenMode::Read)
            .expect("open listofgames storage");

        let mut tested = 0usize;
        for entry in games.list_entries().expect("list listofgames") {
            if !entry.is_storage {
                continue;
            }
            let sub = games
                .open_sub_cp1251(&entry.name_cp1251, OpenMode::Read)
                .expect("open save storage");
            let Ok(raw) = sub.read_stream_all("XAI") else {
                continue;
            };
            let path = &entry.name_utf8;
            let decoded = TotlStream::decode(&raw).expect("decode retail XAI");
            let saved_now = decoded
                .sections
                .iter()
                .find_map(|s| match s {
                    TotlSection::Glbl(g) => Some(g.saved_now),
                    _ => None,
                })
                .expect("GLBL present");

            let mut world = scaffold_world_for_stream(&decoded);
            let rng_idx_before = (world.world_rng.index1, world.world_rng.index2);
            let mut host = NullAiHost {
                game_time: saved_now,
                ..NullAiHost::new()
            };

            world
                .load_from_xai(&raw, &mut host)
                .unwrap_or_else(|e| panic!("load_from_xai failed for {path}: {e}"));

            // GLBL restore must NOT mutate world_rng indices.
            assert_eq!(
                (world.world_rng.index1, world.world_rng.index2),
                rng_idx_before,
                "world_rng indices mutated for {path}"
            );
            // Every loaded player must have triggered on_ai_event 1 and 9 (when !b792).
            assert_eq!(
                host.ai_events.len(),
                world.players.len() * 2,
                "fix_players event count mismatch for {path}"
            );
            // Every loaded present must have triggered on_present_changed(id, true).
            assert_eq!(
                host.present_changes.len(),
                world.presents.len(),
                "present hook count mismatch for {path}"
            );
            // Every obstacle must have fired update_switch.
            assert_eq!(host.switches.len(), world.obstacles.len());
            // No missing-entity diagnostics (92/104/244/418/464/503/653..656/676..679/741/1640).
            assert!(
                !host
                    .diagnostics
                    .iter()
                    .any(|d| matches!(d.line, 92 | 104 | 244 | 418 | 464 | 503 | 653..=656 | 676..=679 | 741 | 1640)),
                "unexpected load diagnostics for {path}: {:?}",
                host.diagnostics
            );

            // Re-serialize at the same clock and verify byte-for-byte wire identity
            // (byte comparison also handles retail NaN floats where `PartialEq` is false).
            let reencoded = world.save_to_xai(&host);
            assert_eq!(
                reencoded, raw,
                "byte-for-byte round-trip mismatch for {path}"
            );
            let redecoded = TotlStream::decode(&reencoded).expect("re-decode saved XAI");
            assert_eq!(
                redecoded.sections.len(),
                decoded.sections.len(),
                "section count mismatch for {path}"
            );
            tested += 1;
        }
        assert!(tested > 0, "expected at least one retail XAI stream");
    }

    #[test]
    fn time_rebasing_shifts_only_retail_rebased_fields() {
        let mut src = AiWorld::new();
        src.way_crc = 0x1234_5678;
        src.globals.last_speed_time = 10.0;
        src.globals.last_police_time = 20.0;
        src.globals.last_human_load_time = 30.0;
        src.globals.d6d8 = f64::MAX; // DBL_MAX stays untouched
        src.globals.d190 = 42.0; // NOT rebased!
        src.globals.start_time = 50.0;
        src.globals.next_race_time = 60.0;
        src.globals.obstacle_next_time = 70.0;
        src.towns.push(Town {
            name: "T0".to_owned(),
            entries: vec![TownEntry {
                node_id: 0,
                flags: 1,
                slot0: Some(OrderTemplateNode {
                    cargo_id: 1,
                    timestamp: 80.0,
                    duration: 12.0,
                    ..OrderTemplateNode::default()
                }),
                slot1: None,
            }],
            ..Town::default()
        });
        let pid = src.add_player("hero");
        {
            let pl = src.players.get_mut(&pid).unwrap();
            pl.kind = 1;
            pl.deal_time = 15.0;
            pl.d784 = 25.0;
            pl.d800 = 35.0; // NOT rebased!
            pl.licences = vec![90.0, f64::MAX];
        }
        src.insert_present(Present {
            created_time: 55.0,
            order_node: Some(OrderTemplateNode {
                cargo_id: 2,
                timestamp: 111.0, // NOT rebased in Load_Present!
                ..OrderTemplateNode::default()
            }),
            ..Present::default()
        });

        let save_host = NullAiHost {
            game_time: 100.0,
            ..NullAiHost::new()
        };
        let bytes = src.save_to_xai(&save_host);

        let mut dst = AiWorld::new();
        dst.way_crc = 0x1234_5678;
        dst.towns.push(Town {
            name: "T0".to_owned(),
            entries: vec![TownEntry::default()],
            ..Town::default()
        });
        let mut load_host = NullAiHost {
            game_time: 200.0, // +100.0 shift
            ..NullAiHost::new()
        };
        dst.load_from_xai(&bytes, &mut load_host).expect("load");

        assert_eq!(dst.globals.saved_now, 100.0);
        assert_eq!(dst.globals.last_speed_time, 110.0);
        assert_eq!(dst.globals.last_police_time, 120.0);
        assert_eq!(dst.globals.last_human_load_time, 130.0);
        assert_eq!(dst.globals.d6d8.to_bits(), f64::MAX.to_bits());
        assert_eq!(dst.globals.d190, 42.0);
        assert_eq!(dst.globals.start_time, 150.0);
        assert_eq!(dst.globals.next_race_time, 160.0);
        assert_eq!(dst.globals.obstacle_next_time, 170.0);
        assert_eq!(dst.towns[0].entries[0].slot0.unwrap().timestamp, 180.0);
        let pl = dst.players.values().next().unwrap();
        assert_eq!(pl.deal_time, 115.0);
        assert_eq!(pl.d784, 125.0);
        assert_eq!(pl.d800, 35.0);
        assert_eq!(pl.licences[0], 190.0);
        assert_eq!(pl.licences[1].to_bits(), f64::MAX.to_bits());
        let pr = dst.presents.values().next().unwrap();
        assert_eq!(pr.created_time, 155.0);
        assert_eq!(pr.order_node.unwrap().timestamp, 111.0);
    }

    #[test]
    fn negative_and_edge_case_diagnostics_fail_closed() {
        // 1. Truncated stream returns Err(SaveLoadError) without panicking.
        let mut world = AiWorld::new();
        let mut host = NullAiHost::new();
        assert!(
            world
                .load_from_xai(b"TOTL\x10\x00\x00\x00bad", &mut host)
                .is_err()
        );

        // 2. Load_Town 0xFFFFFFFF node logs f8 then f4 before skipping OOB entry_index;
        //    GLBL version & way_crc mismatch emit lines 92 and 104;
        //    duplicate vr_id emits line 398;
        //    OOB parking_id/slot_index emit 653..656 & 676..679 without panicking;
        //    local human skipped from listed/waiting lists;
        //    missing player ref emits line 1640;
        //    b792 true emits line 741.
        let mut src = AiWorld::new();
        src.way_crc = 0xDEAD_BEEF;
        src.towns.push(Town {
            name: "T0".to_owned(),
            entries: vec![TownEntry::default()],
            ..Town::default()
        });
        let p_human = src.add_player("human");
        {
            let pl = src.players.get_mut(&p_human).unwrap();
            pl.kind = 1;
            pl.vr_id = 77;
            pl.listed_flag = 1;
            pl.state = 5;
        }
        let p_mkt = src.add_player("mkt_ai");
        {
            let pl = src.players.get_mut(&p_mkt).unwrap();
            pl.kind = 2;
            pl.vr_id = 77; // duplicate vrId
            pl.state = 256;
            pl.parking_id = -1; // triggers 653 (9534) + 654 (Invalid ParkingId)
            pl.parking_slot = 0;
            // Verify DriverVehicle default id0 == u32::MAX and single-source vehicle_descr_idx.
            let mut drv = DriverVehicle::default();
            assert_eq!(drv.id0, u32::MAX);
            drv.vehicle_descr_idx = 5;
            let wire = drv.to_wire(|_| None);
            assert_eq!(wire.vehicle_a, 5);
            assert_eq!(wire.vehicle_b, 5);
        }
        let p_dlr = src.add_player("dlr_ai");
        {
            let pl = src.players.get_mut(&p_dlr).unwrap();
            pl.kind = 2;
            pl.state = 257;
            pl.parking_id = 0;
            pl.parking_slot = 99; // OOB slot triggers 679 (9535)
        }
        let mut stream = src.build_totl_stream();
        // Tamper GLBL version, inject unresolved "ghost_boss" via wire SblkChunk, and add OOB 0xFFFFFFFF TNDE node.
        for sec in &mut stream.sections {
            if let TotlSection::Glbl(g) = sec {
                g.version = 0x1111_1111;
            }
            if let TotlSection::Plrs(plrs) = sec
                && let PlayerBody::Plyd(subs) = &mut plrs[0].body
            {
                for sub in subs {
                    if let PlydSubchunk::Sblk(sblk) = sub {
                        sblk.boss_name = Some("ghost_boss".to_owned());
                    }
                }
            }
            if let TotlSection::Twns(twns) = sec {
                twns[0].nodes.push(TownNodeWire {
                    entry_index: 999,
                    node: crate::saveload::OrderNodeWire {
                        f0: 0xFFFF_FFFF,
                        f4: 44,
                        f8: 88,
                        ..Default::default()
                    },
                });
            }
        }
        let bytes = stream.encode();

        let mut dst = AiWorld::new();
        dst.way_crc = 0x0000_0001; // mismatch -> line 104
        dst.towns.push(Town {
            name: "T0".to_owned(),
            entries: vec![TownEntry::default()],
            ..Town::default()
        });
        dst.parkings.push(Parking {
            name: "P0".to_owned(),
            slots: vec![ParkingSlot::default()],
            ..Parking::default()
        });
        let mut host = NullAiHost::new();
        dst.load_from_xai(&bytes, &mut host).expect("load");

        assert!(host.diagnostics.iter().any(|d| d.line == 92));
        assert!(host.diagnostics.iter().any(|d| d.line == 104));
        assert!(host.diagnostics.iter().any(|d| d.line == 256));
        assert_eq!(
            host.sys_logs,
            vec![
                ("additional: ".to_owned(), 88),
                ("additional: ".to_owned(), 44)
            ]
        );
        assert!(host.diagnostics.iter().any(|d| d.line == 398));
        assert!(
            host.diagnostics
                .iter()
                .any(|d| d.line == 1640 && d.arg_a == "ghost_boss")
        );
        // Unresolved PlayerRef must clear its stale name and serialize as None on re-save.
        let loaded_human = dst.players.values().find(|p| p.name == "human").unwrap();
        assert_eq!(loaded_human.boss.id, None);
        assert_eq!(loaded_human.boss.name, None);
        let resaved = dst.build_totl_stream();
        if let Some(TotlSection::Plrs(plrs)) = resaved
            .sections
            .iter()
            .find(|s| matches!(s, TotlSection::Plrs(_)))
            && let PlayerBody::Plyd(subs) = &plrs[0].body
            && let Some(PlydSubchunk::Sblk(sblk)) =
                subs.iter().find(|s| matches!(s, PlydSubchunk::Sblk(_)))
        {
            assert_eq!(sblk.boss_name, None);
        } else {
            panic!("expected re-saved human SblkChunk");
        }
        // Local human listed_flag=1 / state=5 still recomputed flags via player_update_flags.
        assert_ne!(loaded_human.flags & crate::drivers::PLAYER_FLAG_LISTED, 0);
        assert_ne!(loaded_human.flags & crate::drivers::PLAYER_FLAG_RACING, 0);
        assert!(host.diagnostics.iter().any(|d| d.line == 653));
        assert!(host.diagnostics.iter().any(|d| d.line == 654));
        assert!(host.diagnostics.iter().any(|d| d.line == 679));
        // Local human must NOT be added to listed_players or waiting_players.
        assert!(dst.listed_players.is_empty());
        assert!(dst.waiting_players.is_empty());

        // Verify Load_FixPlayers routed through ai_player_event set b792 == true on all loaded
        // players so post-load events deliver, and re-running fix_players emits line 741 when b792 is true.
        let first_pid = *dst.players.keys().next().unwrap();
        assert!(dst.players.values().all(|p| p.b792));
        host.ai_events.clear();
        let _ = dst.ai_player_event(first_pid, 5, 0, &mut host);
        assert_eq!(host.ai_events, vec![(first_pid, 5, 0)]);

        host.diagnostics.clear();
        host.ai_events.clear();
        for (&pid, pl) in &mut dst.players {
            pl.b792 = pid == first_pid;
        }
        dst.fix_players(&mut host);
        assert!(host.diagnostics.iter().any(|d| d.line == 741));
        assert_eq!(host.ai_events.len(), (dst.players.len() - 1) * 2);
    }

    #[test]
    fn licence_movie_shown_persists_in_sblk_reserved24_with_retail_zero_fallback() {
        let mut src = AiWorld::new();
        let mut host = NullAiHost::new();
        let p_shown = src.add_player("Shown");
        let p_enhanced_unshown = src.add_player("EnhancedUnshown");
        let p_legacy_with_lic = src.add_player("LegacyLic");
        let _p_legacy_empty = src.add_player("LegacyEmpty");

        src.players.get_mut(&p_shown).unwrap().reserved24[16] = 0x5A;
        src.mark_player_licence_movie_shown(p_shown);
        // Simulate a ENet wire protocol save with explicit -1.0 marker even when licences are present.
        {
            let pl = src.players.get_mut(&p_enhanced_unshown).unwrap();
            pl.reserved24[..8].copy_from_slice(&(-1.0_f64).to_le_bytes());
            pl.licences = vec![200.0];
        }
        // Simulate legacy retail 0.0 marker with and without licences.
        src.players.get_mut(&p_legacy_with_lic).unwrap().licences = vec![300.0];

        let stream = src.build_totl_stream();
        let Some(TotlSection::Plrs(plrs)) = stream
            .sections
            .iter()
            .find(|s| matches!(s, TotlSection::Plrs(_)))
        else {
            panic!("expected Plrs section");
        };
        for entry in plrs {
            let PlayerBody::Plyd(subs) = &entry.body else {
                continue;
            };
            let Some(PlydSubchunk::Sblk(sblk)) =
                subs.iter().find(|s| matches!(s, PlydSubchunk::Sblk(_)))
            else {
                continue;
            };
            let mark = f64::from_le_bytes(sblk.reserved24[..8].try_into().unwrap());
            match entry.name.as_str() {
                "Shown" => {
                    assert_eq!(mark, 1.0);
                    assert_eq!(sblk.reserved24[16], 0x5A);
                }
                "EnhancedUnshown" => assert_eq!(mark, -1.0),
                "LegacyLic" | "LegacyEmpty" => assert_eq!(mark, 0.0),
                _ => {}
            }
        }

        let bytes = stream.encode();
        let mut dst = AiWorld::new();
        dst.load_from_xai(&bytes, &mut host).expect("load_from_xai");
        let by_name = |name: &str| {
            dst.players
                .values()
                .find(|p| p.name == name)
                .expect("player")
        };
        assert!(by_name("Shown").licence_movie_shown);
        assert_eq!(by_name("Shown").reserved24[16], 0x5A);
        assert!(!by_name("EnhancedUnshown").licence_movie_shown);
        assert!(by_name("LegacyLic").licence_movie_shown);
        assert!(!by_name("LegacyEmpty").licence_movie_shown);

        // Regression: spending/expiring all licences on a continued legacy retail save must still
        // persist `licence_movie_shown = true` as `1.0` on subsequent save/load.
        let legacy_pid = by_name("LegacyLic").id;
        dst.players.get_mut(&legacy_pid).unwrap().licences.clear();
        let bytes2 = dst.save_to_xai(&host);
        let mut dst2 = AiWorld::new();
        dst2.load_from_xai(&bytes2, &mut host)
            .expect("reload after licences cleared");
        let reloaded_legacy = dst2
            .players
            .values()
            .find(|p| p.name == "LegacyLic")
            .expect("LegacyLic");
        assert!(reloaded_legacy.licences.is_empty());
        assert!(reloaded_legacy.licence_movie_shown);
        assert_eq!(
            f64::from_le_bytes(reloaded_legacy.reserved24[..8].try_into().unwrap()),
            1.0
        );
    }
}
