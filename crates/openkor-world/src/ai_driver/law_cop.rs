use openkor_ai::host::AiHost;
use openkor_ai::ids::PlayerId;
use openkor_ai::saveload::GiltChunk;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::ai_driver::{
    CopKind6Probe, CopStepInput, cop_ambush_check, cop_lane_select, cop_shoot_ray, cop_step_compute,
};

use crate::ids::{CabId, TruckCarId};
use crate::truck_world::TruckCore;
use crate::{le_or_unordered, v3};

use super::driver_fsm::{ai_car_frame, fx_vehicle_near};
use super::{
    AiDriverHost, AiVehicleId, LR_ONE, body_active_matrix, body_room, eff_kind_flag,
    player_vehicle_player,
};

const PH_CAR_HEALTH_SCALE: f64 = f64::from_bits(0x40b3_8800_0000_0000); // 5000.0 (`g_ph64b848`)
const PH_CAR_BASE: f64 = f64::from_bits(0x408f_4000_0000_0000); // 1000.0 (`g_ph64b730`)
const PH_PRESENT_SCALE: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1 (`g_ph64b5b8`)
const PH_SCENERY_SCALE: f64 = f64::from_bits(0x4072_c000_0000_0000); // 300.0 (`g_ph64b690`)
const PH_LAW_EXPIRE_MS: f64 = f64::from_bits(0x4105_f900_0000_0000); // 180000.0 (`g_ph64cab8`)
const PH_FINE_THRESHOLD: f64 = f64::from_bits(0x4059_0000_0000_0000); // 100.0 (`g_ph64b6a0`)
pub(super) const COP_BULLET_POWER: f32 = f32::from_bits(0x3dcc_cccd); // 0.1f (`0x3DCCCCCD`)

#[inline]
fn ph_calm(law: &GiltChunk) -> bool {
    le_or_unordered(law.cglt0.d0, 0.0)
        && law.tail.b0 == 0
        && le_or_unordered(law.tail.d40, 0.0)
        && le_or_unordered(law.tail.d48, 0.0)
        && le_or_unordered(law.tail.d56, 0.0)
        && law.tail.b64 == 0
}

#[allow(clippy::too_many_arguments)]
fn ph_hit<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    pl: PlayerId,
    is_bandit_tally: bool,
    amount: f64,
    kind: i32,
    cab_id: Option<CabId>,
    stamp: bool,
    driver_host: &H,
) {
    let mut law = ai.player_law(pl);
    if is_bandit_tally {
        law.cglt1.d0 += amount;
        law.cglt1.i8 |= eff_kind_flag(kind);
    } else {
        law.cglt0.d0 += amount;
        law.cglt0.i8 |= eff_kind_flag(kind);
    }
    ai.player_set_law(pl, law);
    if stamp && let Some(cab) = cab_id.and_then(|c| core.cabs.get_mut(c)) {
        cab.ai_driver.last_hit_16544 = driver_host.tsc_now_ms();
    }
}

/// Evaluates player hit-law tallies, 180s law expiry, `warn_cnt_20944` state
/// transitions, and room-aware route matrix sync (`Car_HitsAndFrame`,
/// `src/truck/effects.cpp:10432`).
pub fn car_hits_and_frame<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    vehicle: AiVehicleId,
    flags: u32,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) {
    let Some(vi) = driver_host.vehicle_info(core, vehicle) else {
        return;
    };
    let is_player_car = driver_host.player_vehicle_id(core) == Some(vehicle);

    if is_player_car {
        core.ai_drivers.player_hit_flag_6f33c0 = 0;
        if let Some(pl) = vi.player
            && (flags & 0x4000) == 0
        {
            if let Some(hit) = driver_host.vehicle_take_hit(core, vehicle)
                && hit.kind != 0
            {
                let my_pos_mat = body_active_matrix(core, vi.body);
                let my_pos = Vec3::new(my_pos_mat.m[9], my_pos_mat.m[10], my_pos_mat.m[11]);

                if let Some(oc) = hit.other_vehicle {
                    let v =
                        driver_host.vehicle_health(core, oc) * PH_CAR_HEALTH_SCALE + PH_CAR_BASE;
                    let mut done = false;
                    if let Some(o_info) = driver_host.vehicle_info(core, oc)
                        && let Some(opl) = o_info.player
                    {
                        let st = ai.player_kind(opl);
                        if st == 6 || st == 5 {
                            if v > LR_ONE {
                                ph_hit(
                                    core,
                                    ai,
                                    pl,
                                    st == 6,
                                    v + v,
                                    hit.kind,
                                    vi.cab,
                                    true,
                                    driver_host,
                                );
                            }
                            done = true;
                        }
                    }
                    if !done && fx_vehicle_near(core, ai, my_pos, driver_host) && v > LR_ONE {
                        ph_hit(core, ai, pl, false, v, hit.kind, vi.cab, true, driver_host);
                    }
                } else if let Some(other_res_id) = hit.other_resource_id
                    && fx_vehicle_near(core, ai, my_pos, driver_host)
                {
                    let class_id = other_res_id / 1000;
                    let mut x = 0.0;
                    let mut have = false;
                    if class_id == 231 {
                        let mut cur = ai.present_first();
                        let mut found_present = None;
                        while let Some(pid) = cur {
                            let pf = ai.present_state_flags(pid, ai_host);
                            if (pf & 64) != 0
                                && (pf & 32) == 0
                                && ai.present_vehicle_id(pid) == other_res_id
                            {
                                found_present = Some(pid);
                                break;
                            }
                            cur = ai.present_next(pid);
                        }
                        if let Some(present_id) = found_present {
                            let human_pl = player_vehicle_player(core, driver_host);
                            if let Some(pdata) = ai.get_present_data(human_pl, present_id, ai_host)
                            {
                                x = f64::from(hit.amount)
                                    * pdata.order_info.pay_base
                                    * PH_PRESENT_SCALE;
                                have = true;
                            }
                        }
                    } else if class_id == 201 || class_id == 202 {
                        x = f64::from(hit.amount) * PH_SCENERY_SCALE;
                        have = true;
                    }
                    if have && x > LR_ONE {
                        ph_hit(core, ai, pl, false, x, hit.kind, vi.cab, false, driver_host);
                    }
                }
            }

            // Calm / law expiry / warn_cnt_20944 state machine.
            let t = vi
                .cab
                .and_then(|c| core.cabs.get(c))
                .map_or(0.0, |c| c.ai_driver.last_hit_16544)
                + PH_LAW_EXPIRE_MS;
            let mut law = ai.player_law(pl);
            if driver_host.tsc_now_ms() > t {
                law.cglt0.d0 = 0.0;
                law.cglt0.i8 = 0;
                law.cglt1.d0 = 0.0;
                law.cglt1.i8 = 0;
                ai.player_set_law(pl, law);
            }
            let mut sync = driver_host
                .vehicle_info(core, vehicle)
                .map_or(vi.sync, |v| v.sync);
            let st = &mut sync.warn_cnt_20944;
            if *st < 30 {
                if le_or_unordered(law.cglt0.d0, PH_FINE_THRESHOLD) {
                    if *st < 20 && ph_calm(&law) {
                        *st = 0;
                    }
                } else if *st == 0 || *st >= 20 {
                    *st = 11;
                } else if *st > 10 && law.cglt0.d0 > PH_CAR_BASE {
                    *st -= 10;
                }
            }
            if !ph_calm(&law) && *st < 30 {
                if *st == 0 || *st >= 20 {
                    *st = 1;
                } else if *st > 10 {
                    *st -= 10;
                }
            }
            if le_or_unordered(law.cglt1.d0, PH_FINE_THRESHOLD) {
                if *st >= 20 && *st < 30 && le_or_unordered(law.cglt1.d0, 0.0) && law.tail.b1 == 0 {
                    *st = 0;
                }
            } else if *st == 0 {
                *st = 21;
            }
            if (law.cglt1.d0 > 0.0 || law.tail.b1 != 0) && *st == 0 {
                *st = 21;
            }
            driver_host.update_vehicle_sync(core, vehicle, sync);
        }
    }

    // Route matrix sync.
    if (flags & 1) == 0 {
        return;
    }
    let Some(pl) = vi.player else {
        return;
    };
    let m1 = body_active_matrix(core, vi.body);
    let w = Mat3x4::translation(vi.anchor_offset_21040).mul_mat(&m1);
    let from = Vec3::new(m1.m[9], m1.m[10], m1.m[11]);
    let to = Vec3::new(w.m[9], w.m[10], w.m[11]);
    let room = body_room(core, vi.body);
    let room_id = driver_host
        .find_room_name_along(room, from, to)
        .map_or(-1, |name| ai.room_id_by_name(&name));
    if room_id == -1 {
        if is_player_car {
            return;
        }
        ai.set_player_matrix(pl, &w.m, ai_host);
        return;
    }
    ai.set_player_matrix_in_room(room_id, pl, &w.m, ai_host);
}

/// Pre-body-step portion of `Cop_Step`: runs `ai_car_frame`, speed-trap radar,
/// warnings, shooting, ambush trigger, and lane selection, returning `Some(fr)`
/// when the cop vehicle body should step this frame.
pub fn cop_step_pre_body<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    cop_vehicle: AiVehicleId,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) -> Option<u32> {
    let mut fr = 0u32;
    if !ai_car_frame(core, ai, cop_vehicle, &mut fr, ai_host, driver_host) {
        return None;
    }
    let (Some(cop_info), Some(player_veh)) = (
        driver_host.vehicle_info(core, cop_vehicle),
        driver_host.player_vehicle_id(core),
    ) else {
        return None;
    };
    let player_info = driver_host.vehicle_info(core, player_veh)?;

    let kind = cop_info.cop_kind_21880;
    if let Some(pc) = player_info.cab.and_then(|c| core.cabs.get_mut(c)) {
        pc.ai_driver.aggressive_16504 = i32::from(!(kind == 5 || kind == 6));
    }

    let pm = body_active_matrix(core, player_info.body);
    let sm = body_active_matrix(core, cop_info.body);
    let cop_pos = [sm.m[9], sm.m[10], sm.m[11]];
    let player_pos = [pm.m[9], pm.m[10], pm.m[11]];

    let cop_pl = cop_info.player?;
    let cop_flags = ai.player_flags(cop_pl);
    let work_order = driver_host.vehicle_working_order(core, cop_vehicle);

    let (player_speed_13100, warn_stamp_16536) = player_info
        .cab
        .and_then(|c| core.cabs.get(c))
        .map_or((0.0, 0.0), |pc| {
            (
                pc.snap.saved_proj_speed_13100,
                pc.ai_driver.warn_stamp_16536,
            )
        });
    let (cop_speed_13100, prev_lane_16500, prev_brake_flags_16488) = cop_info
        .cab
        .and_then(|c| core.cabs.get(c))
        .map_or((0.0, 0, 0), |c| {
            (
                c.snap.saved_proj_speed_13100,
                c.ai_driver.reverse_lane_16500,
                c.ai_driver.brake_mask_16488,
            )
        });

    let mut speed_limit = 0.0;
    let mut police_item16_i0 = 0i32;
    if work_order > 0.3 && kind == 5 && (cop_flags & 0x80000) != 0 {
        speed_limit = ai.query_speed_limit(cop_pl, ai_host);
        if let Some(human_pl) = player_info.player
            && let Some(slots) = ai.player_get_state(human_pl)
        {
            police_item16_i0 = slots[16].dw0 as i32;
        }
    }

    let inp = CopStepInput {
        kind_21880: kind,
        player_mat: pm,
        cop_pos,
        cop_working_order: work_order,
        cop_player_flags: cop_flags,
        speed_limit,
        police_item16_i0,
        player_speed_13100,
        cop_speed_13100,
        warn_cnt_20944: player_info.sync.warn_cnt_20944,
        warn_stamp_16536,
        frame_dt: driver_host.main_view_dt(),
        prev_d21912: cop_info.sync.cop_timer_21912,
        prev_i21924: cop_info.sync.cop_shot_21924,
        prev_lane_16500,
        prev_brake_flags_16488,
    };

    let out = cop_step_compute(
        &inp,
        || driver_host.tsc_now_ms(),
        || {
            let near = fx_vehicle_near(core, ai, v3(cop_pos), driver_host);
            if near {
                CopKind6Probe {
                    vehicle_near_cop: true,
                    law_cglt1_d0: 0.0,
                    law_b1: 0,
                }
            } else {
                let law = player_info
                    .player
                    .map_or_else(GiltChunk::default, |hp| ai.player_law(hp));
                CopKind6Probe {
                    vehicle_near_cop: false,
                    law_cglt1_d0: law.cglt1.d0,
                    law_b1: i32::from(law.tail.b1 != 0),
                }
            }
        },
    );

    let mut player_sync = driver_host
        .vehicle_info(core, player_veh)
        .map_or(player_info.sync, |v| v.sync);
    if out.set_player_dist_20952 {
        player_sync.player_dist_20952 = out.player_dist_20952;
    }
    if out.set_speed_fine {
        core.ai_drivers.fine_limit_6f3488 = out.fine_limit_6f3488;
        core.ai_drivers.fine_speed_6f348c = out.fine_speed_6f348c;
        driver_host.on_speed_fine(out.fine_limit_6f3488, out.fine_speed_6f348c);
        if let Some(me_pl) = player_info.player {
            let mut law = ai.player_law(me_pl);
            law.tail.d40 = out.fine_amount;
            ai.player_set_law(me_pl, law);
        }
    }
    player_sync.warn_cnt_20944 = out.warn_cnt_20944;
    driver_host.update_vehicle_sync(core, player_veh, player_sync);

    if let Some(pc) = player_info.cab.and_then(|c| core.cabs.get_mut(c)) {
        pc.ai_driver.warn_stamp_16536 = out.warn_stamp_16536;
    }

    let mut cop_sync = driver_host
        .vehicle_info(core, cop_vehicle)
        .map_or(cop_info.sync, |v| v.sync);
    cop_sync.cop_timer_21912 = out.d21912;
    cop_sync.cop_shot_21924 = out.i21924;
    driver_host.update_vehicle_sync(core, cop_vehicle, cop_sync);

    if let Some(c) = cop_info.cab.and_then(|cid| core.cabs.get_mut(cid)) {
        c.ai_driver.reverse_lane_16500 = out.lane_16500;
    }

    for &cmd in &out.radio_cmds[..out.radio_cmd_count] {
        driver_host.on_radio_command(core, ai, cmd);
    }

    if out.do_shoot {
        let rand_val = driver_host.rng_i32();
        let (from, to) = cop_shoot_ray(cop_pos, player_pos, out.shoot_spread_k, rand_val);
        let cop_room = body_room(core, cop_info.body);
        driver_host.bullet_fly(
            core,
            ai,
            cop_room,
            v3(from),
            v3(to),
            cop_info.body,
            COP_BULLET_POWER,
        );
    }

    if out.do_ambush && (ai.player_flags(cop_pl) & 0x80000) != 0 {
        let cm = body_active_matrix(core, cop_info.body);
        if cop_ambush_check(&cm, player_pos, out.ambush_order_b) {
            ai.ambush_attack(cop_pl, ai_host);
        }
    }

    if out.do_lane {
        let pos = ai.player_position(cop_pl, ai_host);
        let tangent = ai.road_tangent_f32(pos, ai_host);
        let lane = cop_lane_select(&pm, tangent, out.rel, out.dist);
        if let Some(c) = cop_info.cab.and_then(|cid| core.cabs.get_mut(cid)) {
            c.ai_driver.reverse_lane_16500 = lane;
        }
    }

    if let Some(c) = cop_info.cab.and_then(|cid| core.cabs.get_mut(cid)) {
        c.ai_driver.brake_mask_16488 = out.brake_flags_16488;
    }

    Some(fr)
}

/// Steps a police cruiser (kind `5` chasing, kind `6` stopping): speed radar/fines,
/// warnings, shooting, ambush trigger, lane selection, body step, and hit-law sync
/// (`Cop_Step`, `src/truck/effects.cpp:11825`).
pub fn cop_step<H: AiDriverHost>(
    core: &mut TruckCore,
    ai: &mut AiWorld,
    cop_vehicle: AiVehicleId,
    ai_host: &mut dyn AiHost,
    driver_host: &mut H,
) -> i32 {
    let Some(fr) = cop_step_pre_body(core, ai, cop_vehicle, ai_host, driver_host) else {
        return 0;
    };
    driver_host.on_log_frame("cop_body_step_enter");
    if driver_host.step_vehicle_body(core, ai, cop_vehicle) {
        core.ai_drivers.pending_lamp_shadow_car = TruckCarId::try_from(cop_vehicle).ok();
    }
    driver_host.on_log_frame("cop_body_step_exit");
    car_hits_and_frame(core, ai, cop_vehicle, fr, ai_host, driver_host);
    0
}
