use openkor_formats::cp1251::encode_cp1251;

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiImageRef, UiRect};
use crate::menus::esc_sidebar_transform;
use crate::mess::MessTable;

use super::{
    CarListRow, ContextPanelSnapshot, HudLightsData, HudSnapshot, NoticeCardSnapshot, ScoreRow,
    TOP_HUD_SPLIT_X, TopHudConfig, top_dash_bar_layout_ex,
};

/// Seamless `24 px` empty green-LCD tile inside `m16\tablo.txr` (`[479+424..479+448]`).
const TOP_HUD_SPACER_TILE_SRC_X: f32 = 479.0 + 424.0;
const TOP_HUD_SPACER_TILE_W: f32 = 24.0;

/// Retail `Hd_Lit` (`helicopter.cpp:5334`): shifts ASCII digits `'0'..='9'` and `':'` up by `+16`
/// to select the lit LCD glyphs in `icon.fon`.
#[must_use]
fn hd_lit_bytes(s: &str) -> Vec<u8> {
    s.bytes().map(|b| b.wrapping_add(16)).collect()
}

/// Retail `CopterPanel_Draw` (`src/truck/helicopter.cpp:3155-3316`):
/// non-modal right-hand context panels for Warehouse (`BackOrder.txr`), Town Board (`BackInfo.txr`),
/// Parked Truck for Sale (`BackSale.txr`), and Freelance Driver for Hire (`BackJob.txr`).
pub(super) fn draw_copter_panel(
    dl: &mut UiDrawList,
    ctx: &ContextPanelSnapshot,
    snap: &HudSnapshot,
    mess: &MessTable,
    vw: f32,
    vh: f32,
    blink_2hz: bool,
) {
    // Retail `CopterPanel_Draw` (`helicopter.cpp:3159-3160`): full-height `1200px` panels use
    // `g_cpY = -266` at 768p (`-266..934`, covering `0..vh` seamlessly with zero top/bottom gaps).
    let s = (vh / 768.0).clamp(0.4, 3.0);
    let oy = -266.0 * s;
    let blink_1hz = ((snap.game_time_secs).floor() as i64 & 1) != 0;
    let has_scanner = snap.lights.ai_lights[10] != 0;

    match ctx {
        ContextPanelSnapshot::WarehouseUnload {
            has_order_for_town: false,
            ..
        } => {}
        ContextPanelSnapshot::WarehouseUnload {
            has_order_for_town: true,
            ..
        } => {
            let x = vw - 225.0 * s;
            dl.image_native(
                UiImageRef::esc16("m_16\\backorder.txr"),
                x,
                oy,
                s,
                false,
                true,
            );
            let lbl = mess.get_utf8(56);
            dl.text_retail(
                UiFontId::Matrix1Fon,
                x + 100.0 * s,
                oy + 732.0 * s,
                s,
                UiColor::CYAN,
                TextAlign::Left,
                None,
                if lbl.is_empty() {
                    "РАЗГРУЗКА"
                } else {
                    lbl
                },
            );
        }
        ContextPanelSnapshot::WarehouseOrder {
            bay,
            cargo_name,
            illegal_name,
            destination,
            reward,
            duration_secs,
            weight_tons,
            volume_m3,
            fragility_pct,
            ..
        } => {
            let x = vw - 225.0 * s;
            dl.image_native(
                UiImageRef::esc16("m_16\\backorder.txr"),
                x,
                oy,
                s,
                false,
                true,
            );
            let bay_word = mess.get_utf8(60);
            let hdr = if bay_word.is_empty() {
                format!("СКЛАД {bay}")
            } else {
                format!("{bay_word} {bay}")
            };
            dl.text_retail(
                UiFontId::Matrix1Fon,
                x + 100.0 * s,
                oy + 732.0 * s,
                s,
                UiColor::CYAN,
                TextAlign::Left,
                None,
                hdr,
            );
            let tx = x + 125.0 * s;
            let ty = oy + 557.0 * s;
            if has_scanner
                && blink_1hz
                && let Some(ill) = illegal_name
                && !ill.is_empty()
            {
                dl.text_retail(
                    UiFontId::Matrix2Fon,
                    tx,
                    ty + 15.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    ill,
                );
            } else {
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    tx,
                    ty + 15.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    cargo_name,
                );
            }
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 35.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                destination,
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 55.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("${reward}"),
            );
            let mins = (*duration_secs).max(0) / 60;
            let secs = (*duration_secs).max(0) % 60;
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 75.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{mins:02}:{secs:02}"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 95.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{weight_tons:.2}т"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 115.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{volume_m3:.2}м3"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 135.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{fragility_pct}%"),
            );
        }
        ContextPanelSnapshot::RoadsidePresent {
            cargo_name,
            illegal_name,
            destination,
            reward,
            duration_secs,
            weight_tons,
            volume_m3,
            fragility_pct,
            ..
        } => {
            let x = vw - 225.0 * s;
            dl.image_native(
                UiImageRef::esc16("m_16\\backorder.txr"),
                x,
                oy,
                s,
                false,
                true,
            );
            let tx = x + 125.0 * s;
            let ty = oy + 557.0 * s;
            if has_scanner
                && blink_1hz
                && let Some(ill) = illegal_name
                && !ill.is_empty()
            {
                dl.text_retail(
                    UiFontId::Matrix2Fon,
                    tx,
                    ty + 15.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    ill,
                );
            } else {
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    tx,
                    ty + 15.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    cargo_name,
                );
            }
            if blink_2hz {
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    tx,
                    ty + 35.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    destination,
                );
            }
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 55.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                reward.to_string(),
            );
            let mins = (*duration_secs).max(0) / 60;
            let secs = (*duration_secs).max(0) % 60;
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 75.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{mins}:{secs:02}"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 95.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{weight_tons:.2}т"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 115.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{volume_m3:.2}м3"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 135.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{fragility_pct}%"),
            );
        }
        ContextPanelSnapshot::TownBoard { rows, .. } => {
            let x = vw - 385.0 * s;
            dl.image_native(
                UiImageRef::esc16("m_16\\backinfo.txr"),
                x + 2.0 * s,
                oy,
                s,
                false,
                true,
            );
            let x0 = x + 49.0 * s;
            for (i, r) in rows.iter().take(12).enumerate() {
                let ry = oy + (551.0 + i as f32 * 20.0) * s;
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    x0,
                    ry,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    Some(98.0 * s),
                    &r.cargo_name,
                );
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    x0 + 102.0 * s,
                    ry,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    Some(86.0 * s),
                    &r.company_bay,
                );
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    x0 + 192.0 * s,
                    ry,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    Some(84.0 * s),
                    &r.destination,
                );
                let mins = r.duration_secs.max(0) / 60;
                let secs = r.duration_secs.max(0) % 60;
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    x0 + 280.0 * s,
                    ry,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    format!("{mins:02}:{secs:02}"),
                );
            }
        }
        ContextPanelSnapshot::ParkedCarForSale {
            model_name,
            price,
            power,
            payload,
            is_stolen,
            is_used,
            ..
        } => {
            let x = vw - 225.0 * s;
            dl.image_native(
                UiImageRef::esc16("m_16\\backsale.txr"),
                x,
                oy,
                s,
                false,
                true,
            );
            let tx = x + 103.0 * s;
            let ty = oy + 585.0 * s;
            if has_scanner && blink_1hz && (*is_stolen || *is_used) {
                let tag_id = if *is_stolen { 109 } else { 110 };
                let tag = mess.get_utf8(tag_id);
                dl.text_retail(
                    UiFontId::Matrix2Fon,
                    tx,
                    ty + 15.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    if tag.is_empty() {
                        if *is_stolen {
                            "Ворованная"
                        } else {
                            "Подержанная"
                        }
                    } else {
                        tag
                    },
                );
            } else {
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    tx,
                    ty + 15.0 * s,
                    s,
                    UiColor::WHITE,
                    TextAlign::Left,
                    None,
                    model_name,
                );
            }
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 35.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{price:.2}"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx + 45.0 * s,
                ty + 55.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                power.to_string(),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx + 45.0 * s,
                ty + 75.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                payload.to_string(),
            );
        }
        ContextPanelSnapshot::FreelanceDriverForHire {
            driver_name,
            tariff,
            vehicle_name,
            vehicle_price,
            vehicle_power,
            vehicle_payload,
            photo_idx,
            ..
        } => {
            let x = vw - 225.0 * s;
            dl.image_native(
                UiImageRef::esc16("m_16\\backjob.txr"),
                x,
                oy,
                s,
                false,
                true,
            );
            let p = (*photo_idx).clamp(1, 51);
            dl.image_native(
                UiImageRef::esc16(format!("m16\\escphoto{p:02}.txr")),
                x + 98.0 * s,
                oy + 454.0 * s,
                s,
                false,
                true,
            );
            let tx = x + 103.0 * s;
            let ty = oy + 565.0 * s;
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 15.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                driver_name,
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 35.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{tariff:.2}"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 55.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                vehicle_name,
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx,
                ty + 75.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                format!("{vehicle_price:.2}"),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx + 44.0 * s,
                ty + 95.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                vehicle_power.to_string(),
            );
            dl.text_retail(
                UiFontId::Matrix1Fon,
                tx + 44.0 * s,
                ty + 115.0 * s,
                s,
                UiColor::WHITE,
                TextAlign::Left,
                None,
                vehicle_payload.to_string(),
            );
        }
    }
}

/// Retail `Notice_Draw` kinds `5` (Delivery/License card `m16\mess1/2/4.msk`) &
/// `10` (Police Fine / Event card `m16\mess%d.msk`) (`helicopter.cpp:3433-3514`).
pub(super) fn draw_notice_card(
    dl: &mut UiDrawList,
    card: &NoticeCardSnapshot,
    snap: &HudSnapshot,
    vw: f32,
    vh: f32,
    top_hud: TopHudConfig,
) {
    let (s, _, _) = esc_sidebar_transform(vh);
    let card_w = 280.0 * s;
    let card_h = 405.0 * s;
    let x = vw - card_w;

    match card {
        NoticeCardSnapshot::DeliveryOrLicense {
            kind_arg,
            arg_b,
            gross_pay,
            penalty,
            has_license_flag,
        } => {
            let y = (vh - card_h) * 0.5 + 20.0 * s;
            let asset = if *kind_arg == 0 {
                "m16\\mess4.msk"
            } else if *kind_arg == 1 && !*has_license_flag {
                "m16\\mess1.msk"
            } else {
                "m16\\mess2.msk"
            };
            dl.image_native(UiImageRef::esc16(asset), x, y, s, true, true);
            if *kind_arg > 0 {
                dl.text_retail(
                    UiFontId::MatrixFon,
                    x + 165.0 * s,
                    y + 249.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    None,
                    (arg_b % 100).to_string(),
                );
                dl.text_retail(
                    UiFontId::MatrixFon,
                    x + 129.0 * s,
                    y + 274.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    None,
                    &snap.driver_name,
                );
                dl.text_retail(
                    UiFontId::MatrixFon,
                    x + 165.0 * s,
                    y + 299.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    None,
                    ((*arg_b / 100) / 60).to_string(),
                );
            } else {
                dl.text_retail(
                    UiFontId::MatrixFon,
                    x + 209.0 * s,
                    y + 153.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    None,
                    arg_b.to_string(),
                );
                dl.text_retail(
                    UiFontId::MatrixFon,
                    x + 172.0 * s,
                    y + 195.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    None,
                    penalty.to_string(),
                );
                dl.text_retail(
                    UiFontId::MatrixFon,
                    x + 172.0 * s,
                    y + 216.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    None,
                    gross_pay.to_string(),
                );
                dl.text_retail(
                    UiFontId::MatrixFon,
                    x + 172.0 * s,
                    y + 279.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    None,
                    (gross_pay - penalty).to_string(),
                );
            }
        }
        NoticeCardSnapshot::EventBanner {
            event_id,
            value,
            message,
            fine_limit,
            fine_speed,
        } => {
            let id = (*event_id).clamp(1, 21);
            // Retail `m16\mess16.msk` (radar speeding camera) is `220×230`; all other `mess*.msk` are `280×405`.
            let raw_w = if id == 16 { 220.0 } else { 280.0 };
            let ev_card_w = raw_w * s;
            let ex = vw - ev_card_w;
            let y = top_dash_bar_layout_ex(vw, vh, top_hud).bar_h;
            dl.image_native(
                UiImageRef::esc16(format!("m16\\mess{id}.msk")),
                ex,
                y,
                s,
                true,
                true,
            );
            // Retail `Notice_Draw` case 10 (`helicopter.cpp:3480-3513`) uses absolute screen Y
            // (with the card image anchored at `y = 50`), so card-local offsets are `abs_y - 50`.
            let val_y = if id < 9 || id == 20 {
                98.0
            } else if id < 12 {
                107.0
            } else if id == 16 {
                211.0
            } else if id < 20 {
                381.0
            } else {
                0.0
            };
            if val_y > 0.0 && *value != 0 {
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    ex + ev_card_w * 0.5,
                    y + val_y * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Center,
                    None,
                    format!("${value}"),
                );
            }
            if id == 14 && !message.is_empty() {
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    ex + ev_card_w * 0.5,
                    y + 110.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Center,
                    Some(240.0 * s),
                    message,
                );
            } else if id == 10 || id == 16 {
                let k = if snap.mph_mode { 0.75 } else { 1.0 };
                let lim = (*fine_limit as f32 * k).round() as i32;
                let spd = (*fine_speed as f32 * k).round() as i32;
                if id == 10 {
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        ex + 82.0 * s,
                        y + 222.0 * s,
                        s,
                        UiColor::RETAIL_YELLOW,
                        TextAlign::Left,
                        None,
                        lim.to_string(),
                    );
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        ex + 82.0 * s,
                        y + 268.0 * s,
                        s,
                        UiColor::RETAIL_YELLOW,
                        TextAlign::Left,
                        None,
                        spd.to_string(),
                    );
                } else {
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        ex + 137.0 * s,
                        y + 92.0 * s,
                        s,
                        UiColor::RETAIL_YELLOW,
                        TextAlign::Left,
                        None,
                        lim.to_string(),
                    );
                    dl.text_retail(
                        UiFontId::Matrix1Fon,
                        ex + 137.0 * s,
                        y + 108.0 * s,
                        s,
                        UiColor::RETAIL_YELLOW,
                        TextAlign::Left,
                        None,
                        spd.to_string(),
                    );
                }
            } else if id == 15 && !message.is_empty() {
                dl.text_retail(
                    UiFontId::Matrix1Fon,
                    ex + 45.0 * s,
                    y + 177.0 * s,
                    s,
                    UiColor::RETAIL_YELLOW,
                    TextAlign::Left,
                    Some(190.0 * s),
                    message,
                );
            }
        }
    }
}

/// Strict 1:1 port of `Heli_Dash_Draw` (`src/truck/helicopter.cpp:5352-5663`), with optional
/// Deviation DEV-028 cloned-LCD center spacer at `x = 498` (between trailer and fuel).
pub(super) fn draw_heli_dash_bar(
    dl: &mut UiDrawList,
    snap: &HudSnapshot,
    mess: &MessTable,
    vw: f32,
    vh: f32,
    blink: bool,
    top_hud: TopHudConfig,
) {
    let layout = top_dash_bar_layout_ex(vw, vh, top_hud);
    let bar_left = layout.bar_left;
    let bar_h = layout.bar_h;
    let s = layout.scale;
    let gap = layout.gap_px;
    let tx = |lx: f32| bar_left + lx * s;
    let tx_r = |lx: f32| bar_left + (lx + gap) * s;
    let ty = |ly: f32| ly * s;

    // Active 1024px strip `[479..1503]` of `m16\tablo.txr` (1600x50, opaque)
    if gap <= 0.0 {
        dl.image_rect(
            UiImageRef::esc16("m16\\tablo.txr"),
            UiRect::new(bar_left, 0.0, 1024.0 * s, bar_h),
            Some(UiRect::new(479.0, 0.0, 1024.0, 50.0)),
            UiColor::WHITE,
            false,
            true,
        );
    } else {
        // Deviation DEV-028: split seamlessly at `x = 498` (trailer..fuel) and tile the empty
        // 24 px green-LCD strip across `gap`, keeping outer bar edges pixel-symmetric on screen.
        let left_end_x = bar_left + TOP_HUD_SPLIT_X * s;
        dl.image_rect(
            UiImageRef::esc16("m16\\tablo.txr"),
            UiRect::new(bar_left, 0.0, left_end_x - bar_left, bar_h),
            Some(UiRect::new(479.0, 0.0, TOP_HUD_SPLIT_X, 50.0)),
            UiColor::WHITE,
            false,
            true,
        );
        let mut drawn = 0.0_f32;
        while drawn < gap {
            let chunk = TOP_HUD_SPACER_TILE_W.min(gap - drawn);
            let x0 = bar_left + (TOP_HUD_SPLIT_X + drawn) * s;
            let x1 = bar_left + (TOP_HUD_SPLIT_X + drawn + chunk) * s;
            dl.image_rect(
                UiImageRef::esc16("m16\\tablo.txr"),
                UiRect::new(x0, 0.0, (x1 - x0).max(0.0), bar_h),
                Some(UiRect::new(TOP_HUD_SPACER_TILE_SRC_X, 0.0, chunk, 50.0)),
                UiColor::WHITE,
                false,
                true,
            );
            drawn += chunk;
        }
        let right_start_x = bar_left + (TOP_HUD_SPLIT_X + gap) * s;
        let right_end_x = bar_left + (1024.0 + gap) * s;
        dl.image_rect(
            UiImageRef::esc16("m16\\tablo.txr"),
            UiRect::new(right_start_x, 0.0, right_end_x - right_start_x, bar_h),
            Some(UiRect::new(
                479.0 + TOP_HUD_SPLIT_X,
                0.0,
                1024.0 - TOP_HUD_SPLIT_X,
                50.0,
            )),
            UiColor::WHITE,
            false,
            true,
        );
    }

    let x0 = -10.0_f32;
    let bx = 682.0_f32;
    let by = 11.0_f32;

    // 1. Race standing (`g_hdPos >= 0`)
    if snap.race_standing > 0 {
        dl.text_bytes_retail(
            UiFontId::MatrixFon,
            tx(x0 + 26.0),
            ty(23.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            mess.get_cp1251(89),
        );
        dl.text_bytes_retail(
            UiFontId::IconFon,
            tx(x0 + 26.0),
            ty(43.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            hd_lit_bytes(&snap.race_standing.to_string()),
        );
        dl.text_bytes_retail(
            UiFontId::MatrixFon,
            tx(x0 + 50.0),
            ty(38.0),
            s,
            UiColor::WHITE,
            TextAlign::Center,
            None,
            mess.get_cp1251(95),
        );
        dl.text_bytes_retail(
            UiFontId::IconFon,
            tx(x0 + 63.0),
            ty(43.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            hd_lit_bytes(&snap.race_total.max(1).to_string()),
        );
    }

    // 2. Remaining time (`g_hdTime`)
    dl.text_bytes_retail(
        UiFontId::MatrixFon,
        tx(x0 + 85.0),
        ty(23.0),
        s,
        UiColor::WHITE,
        TextAlign::Left,
        None,
        mess.get_cp1251(90),
    );
    let rem_s = snap.remaining_time_secs.max(0.0) as i32;
    let time_str = format!("{:02}:{:02}", rem_s / 60, rem_s % 60);
    dl.text_bytes_retail(
        UiFontId::IconFon,
        tx(x0 + 85.0),
        ty(43.0),
        s,
        UiColor::WHITE,
        TextAlign::Left,
        None,
        hd_lit_bytes(&time_str),
    );

    // 3. Licences (`g_hdCount > 0`)
    if snap.licences > 0 {
        dl.text_bytes_retail(
            UiFontId::MatrixFon,
            tx(x0 + 154.0),
            ty(23.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            mess.get_cp1251(101),
        );
        dl.text_bytes_retail(
            UiFontId::MatrixFon,
            tx(x0 + 210.0),
            ty(23.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            snap.licences.to_string().into_bytes(),
        );
        let lic_s = snap.licence_time_secs.max(0.0) as i32;
        let lic_str = format!("{:02}:{:02}", lic_s / 60, lic_s % 60);
        dl.text_bytes_retail(
            UiFontId::IconFon,
            tx(x0 + 158.0),
            ty(43.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            hd_lit_bytes(&lic_str),
        );
    }

    // 4. Speed + unit + blinking diff-lock `[\`
    let div = if snap.mph_mode { 1.6 } else { 1.0 };
    let spd = (f64::from(snap.speed_mps.abs()) * 3.6 / div) as i32;
    dl.text_bytes_retail(
        UiFontId::IconFon,
        tx(x0 + 287.0),
        ty(38.0),
        s,
        UiColor::WHITE,
        TextAlign::Right,
        None,
        spd.to_string().into_bytes(),
    );
    let unit_bytes: &[u8] = if snap.mph_mode {
        b"MpH"
    } else {
        mess.get_cp1251(93)
    };
    dl.text_bytes_retail(
        UiFontId::MatrixFon,
        tx(x0 + 291.0),
        ty(40.0),
        s,
        UiColor::WHITE,
        TextAlign::Left,
        None,
        unit_bytes,
    );
    if snap.diff_lock_flag != 0 && blink {
        dl.text_bytes_retail(
            UiFontId::IconFon,
            tx(x0 + 315.0),
            ty(40.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            b"[\\".to_vec(),
        );
    }

    // 5. Gearbox + RPM (`helicopter.cpp:5526-5533`)
    // Deviation DEV-006: format gears >= 10 (`snap.gear >= 11`) as two digits instead of a single ASCII char.
    let gear_num_str: String;
    let gear_bytes: &[u8] = if snap.gear > 1 {
        gear_num_str = (snap.gear - 1).to_string();
        gear_num_str.as_bytes()
    } else if snap.gear == 1 {
        b"N"
    } else {
        b"R"
    };
    let gear_label = mess.format_bytes_cp1251(if snap.auto_gearbox { 91 } else { 92 }, gear_bytes);
    dl.text_bytes_retail(
        UiFontId::MatrixFon,
        tx(x0 + 361.0 + if snap.auto_gearbox { 15.0 } else { 0.0 }),
        ty(23.0),
        s,
        UiColor::WHITE,
        TextAlign::Left,
        None,
        gear_label,
    );
    let rpm_val = (f64::from(snap.rpm_20968.max(0.0)) * 0.6) as i32;
    dl.text_bytes_retail(
        UiFontId::IconFon,
        tx(x0 + 386.0),
        ty(43.0),
        s,
        UiColor::WHITE,
        TextAlign::Right,
        None,
        hd_lit_bytes(&rpm_val.to_string()),
    );
    dl.text_bytes_retail(
        UiFontId::MatrixFon,
        tx(x0 + 386.0),
        ty(40.0),
        s,
        UiColor::WHITE,
        TextAlign::Left,
        None,
        mess.get_cp1251(94),
    );

    // 6. Semitrailer status (`KL` / `MN`)
    let trailer_glyphs: &[u8] = match snap.trailer_state {
        0 => b"KL",
        1 => b"MN",
        _ => {
            if blink {
                b"KL"
            } else {
                b"MN"
            }
        }
    };
    dl.text_bytes_retail(
        UiFontId::IconFon,
        tx(x0 + 458.0),
        ty(40.0),
        s,
        UiColor::WHITE,
        TextAlign::Left,
        None,
        trailer_glyphs,
    );

    // 7. Fuel icon (`?` + `80 + n`, `n in 0..=9`, blinks when `n <= 3`)
    let fuel_n = if snap.fuel_norm > 0.0 {
        (2 - (f64::from(snap.fuel_norm) * -8.0) as i32).clamp(0, 9)
    } else {
        0
    };
    if fuel_n > 3 || blink {
        dl.text_bytes_retail(
            UiFontId::IconFon,
            tx_r(x0 + 512.0),
            ty(40.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            vec![b'?', (80 + fuel_n) as u8],
        );
    }

    // 8. Damage/health icon (`_` car / `O` truck + `80 + m`, blinks when `m <= 3`)
    let wear_m = ((1.0 - f64::from(snap.wear_norm)) * 9.1) as i32;
    let wear_m = wear_m.clamp(0, 9);
    if wear_m > 3 || blink {
        let icon_ch = if snap.lights.is_passenger_car {
            b'_'
        } else {
            b'O'
        };
        dl.text_bytes_retail(
            UiFontId::IconFon,
            tx_r(x0 + 553.0),
            ty(40.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            vec![icon_ch, (80 + wear_m) as u8],
        );
    }

    // 9. Navigation turn signal arrow (`<`, `]`, `;`, `=`)
    if (1..=4).contains(&snap.turn_signal) {
        const ARROWS: [&[u8]; 4] = [b"<", b"]", b";", b"="];
        dl.text_bytes_retail(
            UiFontId::IconFon,
            tx_r(x0 + 608.0),
            ty(40.0),
            s,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            ARROWS[(snap.turn_signal - 1) as usize],
        );
    }

    // 10. Radio Pager (`m16\pager_p.msk`, flashing `m16\pager_a.msk`, 247px scrolling text)
    let sc = snap.pager.scroll_chars;
    let show_pager = snap.pager.visible || sc > 1 || !snap.pager.current_text.is_empty();
    if show_pager {
        dl.image_native(
            UiImageRef::esc16("m16\\pager_p.msk"),
            tx_r(bx),
            ty(by),
            s,
            true,
            true,
        );
        if sc > 1 && sc < 20 && ((sc / 2) & 1) != 0 {
            dl.image_native(
                UiImageRef::esc16("m16\\pager_a.msk"),
                tx_r(bx + 5.0),
                ty(by + 6.0),
                s,
                true,
                true,
            );
        }
        // Retail pager is a single-line ticker; never let embedded newlines spill below the bezel.
        let mut cp = encode_cp1251(&snap.pager.current_text);
        for b in &mut cp {
            if *b == b'\r' || *b == b'\n' {
                *b = b' ';
            }
        }
        if !cp.is_empty() {
            let shown_len = if sc <= 1 {
                cp.len()
            } else {
                (sc - 1).min(cp.len())
            };
            let slice = &cp[..shown_len];
            // Retail `matrix.fon` `defaultWidth = 7`: scroll left once `w > 247` (~35 chars)
            let max_chars = 35usize;
            let off = slice.len().saturating_sub(max_chars);
            dl.set_scissor(Some(UiRect::new(
                tx_r(bx + 32.0),
                ty(by + 2.0),
                249.0 * s,
                28.0 * s,
            )));
            dl.text_bytes_retail(
                UiFontId::MatrixFon,
                tx_r(bx + 34.0),
                ty(by + 23.0),
                s,
                UiColor::WHITE,
                TextAlign::Left,
                Some(248.0 * s),
                slice[off..].to_vec(),
            );
            dl.set_scissor(None);
        }
    }
}

/// Strict 1:1 port of F1 Help overlay (`Hud_DrawOverlays` `m_1296`, `helicopter.cpp:1945-1976`).
pub(super) fn draw_f1_keys_panel(
    dl: &mut UiDrawList,
    snap: &HudSnapshot,
    mess: &MessTable,
    vh: f32,
) {
    let ps = vh / 768.0;
    let hd_y = -266.0_f32;
    let px = |lx: f32| lx * ps;
    let py = |ly: f32| ly * ps;

    dl.image_native(
        UiImageRef::esc16("m_16\\backf1.txr"),
        px(0.0),
        py(hd_y),
        ps,
        false,
        true,
    );

    let xx = 25.0_f32;
    let yy = hd_y + 462.0;

    // Retail fixed key entries matching `Menu_DrawEntry` (`helicopter.cpp:1962-1975`).
    // Byte `0x80` in `matrix1.fon` is the retail Up-Arrow glyph (`↑`).
    const FIXED_ENTRIES: [(usize, &[u8]); 14] = [
        (97, b"0,1-9"),
        (32, b"X"),
        (31, b"Ctrl \x80"),
        (84, b"Ctrl L"),
        (16, b"F1"),
        (20, b"F2"),
        (19, b"F3"),
        (66, b"F4"),
        (106, b"F5"),
        (107, b"F6"),
        (104, b"F8"),
        (105, b"F9"),
        (14, b"Esc"),
        (108, b"Pause"),
    ];

    let mut n = 0usize;
    for (mess_id, key_str) in &snap.f1_key_bindings {
        let ly = yy + ((n % 18) as f32) * 20.0 + 10.0;
        let lx = xx + ((n / 18) as f32) * 170.0;
        dl.text_bytes_retail(
            UiFontId::Matrix1Fon,
            px(lx),
            py(ly),
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            Some(108.0 * ps),
            mess.get_cp1251(*mess_id),
        );
        dl.text_retail(
            UiFontId::Matrix1Fon,
            px(lx + 111.0),
            py(ly),
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            Some(55.0 * ps),
            key_str,
        );
        n += 1;
    }

    for &(mess_id, key_bytes) in &FIXED_ENTRIES {
        let ly = yy + ((n % 18) as f32) * 20.0 + 10.0;
        let lx = xx + ((n / 18) as f32) * 170.0;
        dl.text_bytes_retail(
            UiFontId::Matrix1Fon,
            px(lx),
            py(ly),
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            Some(108.0 * ps),
            mess.get_cp1251(mess_id),
        );
        dl.text_bytes_retail(
            UiFontId::Matrix1Fon,
            px(lx + 111.0),
            py(ly),
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            Some(55.0 * ps),
            key_bytes,
        );
        n += 1;
    }
}

/// Shared 2-column × 4-row multiplayer scoreboard renderer (`Scores_Draw`, `helicopter.cpp:558-577`),
/// used by both the live `F2` Truckball panel and fullscreen multiplayer `EndGame` results.
pub(crate) fn draw_mp_score_rows(
    dl: &mut UiDrawList,
    rows: &[ScoreRow],
    origin_x: f32,
    origin_y: f32,
    scale: f32,
) {
    let mut xx = origin_x + 38.0 * scale;
    for (i, row) in rows.iter().take(8).enumerate() {
        let yy = origin_y + (15.0 + ((i % 4) as f32) * 20.0) * scale;
        dl.text_retail(
            UiFontId::Matrix1Fon,
            xx - 33.0 * scale,
            yy,
            scale,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            None,
            (i + 1).to_string(),
        );
        dl.text_retail(
            UiFontId::Matrix1Fon,
            xx,
            yy,
            scale,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            Some(70.0 * scale),
            &row.name,
        );
        let val_str = if row.is_money {
            format!("${}", row.value as i32)
        } else {
            let t = row.value.max(0.0) as i32;
            format!("{}:{:02}", t / 60, t % 60)
        };
        dl.text_retail(
            UiFontId::Matrix1Fon,
            xx + 74.0 * scale,
            yy,
            scale,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            None,
            val_str,
        );
        if i == 3 {
            xx += 181.0 * scale;
        }
    }
}

/// Strict 1:1 port of F2 Cars/Scores overlay (`Hud_DrawOverlays` `m_1284`, `CarList_Draw` /
/// `Scores_Draw`, `helicopter.cpp:558-577, 864-939, 1978-1991`).
pub(super) fn draw_f2_cars_or_scores_panel(dl: &mut UiDrawList, snap: &HudSnapshot, vh: f32) {
    let ps = vh / 768.0;
    let hd_y = -266.0_f32;
    let px = |lx: f32| lx * ps;
    let py = |ly: f32| ly * ps;

    if !snap.score_rows.is_empty() || (snap.mp_mode != 0 && snap.mp_race_type == 2) {
        dl.image_native(
            UiImageRef::esc16("m_16\\backf2tball.txr"),
            px(0.0),
            py(hd_y),
            ps,
            false,
            true,
        );
        draw_mp_score_rows(dl, &snap.score_rows, px(17.0), py(hd_y + 545.0), ps);
        return;
    }

    dl.image_native(
        UiImageRef::esc16("m_16\\backf2.txr"),
        px(0.0),
        py(hd_y),
        ps,
        false,
        true,
    );
    draw_car_list_rows(dl, snap, px(17.0), py(hd_y + 471.0), ps, 10);
}

/// Shared retail `CarList_Draw` rows (`helicopter.cpp:864-939`), used by both F2 (`BackF2.txr`,
/// `max_lines = 10`) and End-Game (`ShellViewerScreen`, `BackWin`/`BackLoose1`/`BackLoose5`,
/// `max_lines = 3`). Always guarantees the player row appears in the last slot if not in top ranks.
pub fn draw_car_list_rows(
    dl: &mut UiDrawList,
    snap: &HudSnapshot,
    origin_x: f32,
    origin_y: f32,
    ps: f32,
    max_lines: usize,
) {
    let draw_row = |dl: &mut UiDrawList, row: &CarListRow, ly: f32| {
        dl.text_retail(
            UiFontId::Matrix1Fon,
            origin_x + 45.0 * ps,
            ly + 23.0 * ps,
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            Some(70.0 * ps),
            &row.name,
        );
        dl.text_retail(
            UiFontId::Matrix1Fon,
            origin_x + 135.0 * ps,
            ly + 23.0 * ps,
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            None,
            format!("{}%", row.progress_pct),
        );
        dl.text_retail(
            UiFontId::Matrix1Fon,
            origin_x + 220.0 * ps,
            ly + 23.0 * ps,
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            None,
            row.licences.to_string(),
        );
        dl.text_retail(
            UiFontId::Matrix1Fon,
            origin_x + 270.0 * ps,
            ly + 23.0 * ps,
            ps,
            UiColor::RETAIL_YELLOW,
            TextAlign::Left,
            None,
            format!("{:4.1}", row.distance_km),
        );
        if let Some(icon_i) = row.icon_idx
            && icon_i < 8
        {
            let name = format!("m_16\\icon{}.msk", icon_i + 1);
            dl.image_native(UiImageRef::esc16(name), origin_x, ly, ps, true, true);
        }
    };

    let mut drawn_player = false;
    let mut slot = 0usize;
    for row in &snap.car_list {
        if slot >= max_lines {
            break;
        }
        draw_row(dl, row, origin_y + (slot as f32) * 33.0 * ps);
        drawn_player |= row.is_player;
        slot += 1;
        if max_lines >= 2 && slot + 1 == max_lines && !drawn_player {
            break;
        }
    }
    if !drawn_player
        && slot < max_lines
        && let Some(player_row) = snap.car_list.iter().find(|r| r.is_player)
    {
        draw_row(dl, player_row, origin_y + (slot as f32) * 33.0 * ps);
    }
}

/// Strict 1:1 port of F3 Status panel + `Hud_DrawLights` (`helicopter.cpp:1789-1911, 1993-2128`).
pub(super) fn draw_f3_status_panel(dl: &mut UiDrawList, snap: &HudSnapshot, vh: f32, blink: bool) {
    let ps = vh / 768.0;
    let hd_y = -266.0_f32;
    let px = |lx: f32| lx * ps;
    let py = |ly: f32| ly * ps;
    let rect_f = |x0: f32, y0: f32, x1: f32, y1: f32| {
        UiRect::new(
            px(x0),
            py(y0),
            ((x1 - x0) * ps).max(0.0),
            ((y1 - y0) * ps).max(0.0),
        )
    };

    dl.image_native(
        UiImageRef::esc16("m_16\\backf3.txr"),
        px(0.0),
        py(hd_y),
        ps,
        false,
        true,
    );

    let bx = 17.0_f32;
    let by = hd_y + 492.0;

    // Driver name & current vehicle name (`matrix1.fon`)
    dl.text_retail(
        UiFontId::Matrix1Fon,
        px(bx + 2.0),
        py(by),
        ps,
        UiColor::RETAIL_RED,
        TextAlign::Left,
        Some(148.0 * ps),
        &snap.driver_name,
    );
    dl.text_retail(
        UiFontId::Matrix1Fon,
        px(bx + 30.0),
        py(by + 228.0),
        ps,
        UiColor::RETAIL_RED,
        TextAlign::Left,
        Some(145.0 * ps),
        &snap.vehicle_name,
    );

    // Capital / Profit bars (`helicopter.cpp:2010-2045`):
    // Red bar1 = player_value left-to-right; Yellow bar2 = player_profit right-to-left!
    let total = (snap.player_value + snap.player_cargo_value).max(1.0);
    let bar1 = ((snap.player_value * 158.0 / total) as i32).clamp(0, 158) as f32;
    let bar2 = ((snap.player_profit * 158.0 / total) as i32).clamp(0, 158) as f32;
    dl.rect(
        rect_f(bx, by + 95.0, bx + bar1, by + 114.0),
        UiColor::RETAIL_RED,
    );
    dl.rect(
        rect_f(bx + 158.0 - bar2, by + 95.0, bx + 158.0, by + 114.0),
        UiColor::RETAIL_YELLOW,
    );

    // Left text: `$value`, right-aligned text: `$cargo_value` (`matrix.fon`)
    dl.text_retail(
        UiFontId::MatrixFon,
        px(23.0),
        py(hd_y + 605.0),
        ps,
        UiColor::RETAIL_RED,
        TextAlign::Left,
        None,
        format!("${}", snap.player_value as i32),
    );
    dl.text_retail(
        UiFontId::MatrixFon,
        px(bx + 158.0 - 5.0),
        py(hd_y + 605.0),
        ps,
        UiColor::RETAIL_RED,
        TextAlign::Right,
        None,
        format!("${}", snap.player_cargo_value as i32),
    );

    // Active carried order (`helicopter.cpp:2056-2090`)
    let (load1, load2) = if let Some(ord) = &snap.active_order {
        dl.text_retail(
            UiFontId::Matrix1Fon,
            px(bx + 110.0),
            py(by + 60.0),
            ps,
            UiColor::WHITE,
            TextAlign::Left,
            None,
            format!("${}", ord.full_pay as i32),
        );
        if ord.full_pay > 0.0 {
            let ord_w = ((ord.remaining_pay * 99.0 / ord.full_pay) as f32).clamp(0.0, 99.0);
            dl.rect(
                rect_f(17.0, hd_y + 557.0, 17.0 + ord_w, hd_y + 565.0),
                UiColor::RETAIL_RED,
            );
        }
        let illegal_blink = snap.lights.ai_lights[10] != 0 && ord.illegal_name.is_some();
        let (cargo_font, cargo_str) = if illegal_blink && blink {
            (
                UiFontId::Matrix2Fon,
                ord.illegal_name.as_deref().unwrap_or(&ord.cargo_name),
            )
        } else {
            (UiFontId::Matrix1Fon, ord.cargo_name.as_str())
        };
        dl.text_retail(
            cargo_font,
            px(bx + 3.0),
            py(by + 52.0),
            ps,
            UiColor::WHITE,
            TextAlign::Left,
            Some(104.0 * ps),
            cargo_str,
        );
        dl.text_retail(
            UiFontId::Matrix1Fon,
            px(bx + 3.0),
            py(by + 64.0),
            ps,
            UiColor::WHITE,
            TextAlign::Left,
            Some(148.0 * ps),
            &ord.destination,
        );
        (
            ord.load_mass_px.clamp(0, 76) as f32,
            ord.load_vol_px.clamp(0, 76) as f32,
        )
    } else {
        (0.0, 0.0)
    };

    // Six load/wear gauge bars (`g_hd_gauge = 76.0`, `helicopter.cpp:2095-2120`)
    let g = &snap.lights;
    let g_scale = 76.0_f32;
    dl.rect(
        rect_f(bx, by + 136.0, bx + load1, by + 144.0),
        UiColor::RETAIL_RED,
    );
    dl.rect(
        rect_f(
            bx,
            by + 166.0,
            bx + (g.ramp_16164 * g_scale).clamp(0.0, g_scale),
            by + 174.0,
        ),
        UiColor::RETAIL_RED,
    );
    dl.rect(
        rect_f(
            bx,
            by + 196.0,
            bx + (g.ramp_16060 * g_scale).clamp(0.0, g_scale),
            by + 204.0,
        ),
        UiColor::RETAIL_RED,
    );
    dl.rect(
        rect_f(bx + 79.0, by + 136.0, bx + 79.0 + load2, by + 144.0),
        UiColor::RETAIL_RED,
    );
    dl.rect(
        rect_f(
            bx + 79.0,
            by + 166.0,
            bx + 79.0 + (g.ramp_16216 * g_scale).clamp(0.0, g_scale),
            by + 174.0,
        ),
        UiColor::RETAIL_RED,
    );
    dl.rect(
        rect_f(
            bx + 79.0,
            by + 196.0,
            bx + 79.0 + ((1.0 - g.f15552) * g_scale).clamp(0.0, g_scale),
            by + 204.0,
        ),
        UiColor::RETAIL_RED,
    );

    // Schematic & all 21 upgrade/warning icon pairs (`Hud_DrawLights`, `helicopter.cpp:1789-1911`)
    draw_hud_lights(dl, g, 0.0, hd_y, ps, false);

    // Driver photo (retail `escphoto53.txr` is a 50×50 scratchpad populated via `COPY_STEP2` from
    // the player's `100×100` `m16\escphoto{:02}.txr` portrait).
    let player_photo = (snap.player_photo_idx + 1).clamp(1, 51);
    dl.image_native(
        UiImageRef::esc16(format!("m16\\escphoto{player_photo:02}.txr")),
        px(17.0),
        py(hd_y + 422.0),
        ps * 0.5,
        false,
        true,
    );
}

/// Exact 1:1 port of `Hud_DrawLights` (`src/truck/helicopter.cpp:1789-1911`), covering all 21
/// upgrade/warning slots for both trucks (`na`) and passenger cars (`nb`, `c`-suffixed sprites).
pub fn draw_hud_lights(
    dl: &mut UiDrawList,
    g: &HudLightsData,
    x: f32,
    y: f32,
    ps: f32,
    alt_service: bool,
) {
    let draw_msk = |dl: &mut UiDrawList, lx: f32, ly: f32, name: &str| {
        dl.image_native(
            UiImageRef::esc16(name),
            (x + lx) * ps,
            (y + ly) * ps,
            ps,
            true,
            true,
        );
    };
    let on = |k: usize| g.ai_lights[k];
    const RAMP_ON: f32 = 0.5;
    const RAMP_LOW: f32 = 0.99;

    if g.is_passenger_car {
        let base_tex = if alt_service {
            "m_16\\servcar.txr"
        } else {
            "m_16\\upgradec.txr"
        };
        dl.image_native(
            UiImageRef::esc16(base_tex),
            (x + 17.0) * ps,
            (y + 722.0) * ps,
            ps,
            false,
            true,
        );

        if on(3) != 0 {
            draw_msk(dl, 117.0, 809.0, "m_16\\up_susp_1.msk");
        }
        if g.ramp_16216 >= RAMP_ON && on(4) != 0 {
            draw_msk(dl, 40.0, 788.0, "m_16\\up_vbrakec_1.msk");
        }
        if on(5) != 0 {
            draw_msk(dl, 43.0, 790.0, "m_16\\up_ebrakec_1.msk");
        }
        if on(6) != 0 {
            draw_msk(dl, 23.0, 755.0, "m_16\\up_shassisc_1.msk");
        }
        if on(7) != 0 {
            draw_msk(dl, 60.0, 757.0, "m_16\\up_glassc_1.msk");
        }
        if on(17) != 0 {
            draw_msk(dl, 25.0, 776.0, "m_16\\up_hlightsc_1.msk");
        }
        if g.ramp_16060 >= RAMP_ON && on(0) != 0 {
            draw_msk(dl, 33.0, 809.0, "m_16\\up_engine_1.msk");
        }
        if on(1) != 0 {
            draw_msk(dl, 61.0, 809.0, "m_16\\up_oil_1.msk");
        }
        if on(18) != 0 {
            draw_msk(dl, 50.0, 756.0, "m_16\\up_snorkelc_1.msk");
        }
        if g.ramp_16164 >= RAMP_ON && (on(9) == 1 || on(9) == 2) {
            draw_msk(dl, 36.0, 783.0, "m_16\\up_tirec_1.msk");
            draw_msk(dl, 114.0, 783.0, "m_16\\up_tirec_1.msk");
        }
        if on(13) != 0 {
            draw_msk(dl, 123.0, 770.0, "m_16\\up_ftankc_1.msk");
        }
        if on(2) != 0 {
            draw_msk(dl, 117.0, 726.0, "m_16\\up_abs_1.msk");
        }
        if on(15) != 0 {
            draw_msk(dl, 63.0, 754.0, "m_16\\up_radar_1.msk");
        }
        if on(16) != 0 {
            draw_msk(dl, 61.0, 726.0, "m_16\\up_stealthc_1.msk");
        }
        if on(10) != 0 {
            draw_msk(dl, 33.0, 726.0, "m_16\\up_scan_1.msk");
        }
        if on(12) != 0 {
            draw_msk(dl, 89.0, 809.0, "m_16\\up_fire_1.msk");
        }
        if on(8) != 0 {
            draw_msk(dl, 89.0, 726.0, "m_16\\up_navig_1.msk");
        }
        if on(11) != 0 {
            draw_msk(dl, 33.0, 766.0, "m_16\\up_signal_1.msk");
        }

        // Damage/warning `_0.msk` overlays (`helicopter.cpp:1838-1854`)
        if g.ramp_16060 < RAMP_LOW {
            draw_msk(dl, 33.0, 809.0, "m_16\\up_engine_0.msk");
        }
        if g.ramp_16216 < RAMP_ON {
            draw_msk(dl, 40.0, 788.0, "m_16\\up_vbrakec_0.msk");
        }
        if (g.flags_15508 & 3) != 0 {
            draw_msk(dl, 36.0, 783.0, "m_16\\up_tirec_0.msk");
        }
        if (g.flags_15508 & 12) != 0 {
            draw_msk(dl, 114.0, 783.0, "m_16\\up_tirec_0.msk");
        }
        if g.i15504 > 0 {
            draw_msk(dl, 68.0, 776.0, "m_16\\up_transmissc_0.msk");
        }
        if g.i15512 > 0 {
            draw_msk(dl, 51.0, 767.0, "m_16\\up_wheelc_0.msk");
        }
        if g.sum_abs9 > 3 {
            draw_msk(dl, 23.0, 755.0, "m_16\\up_shassisc_0.msk");
        }
        if g.has_input {
            draw_msk(dl, 25.0, 776.0, "m_16\\up_hlightsc_0.msk");
        }
        return;
    }

    // Truck layout (`helicopter.cpp:1856-1910`)
    let base_tex = if alt_service {
        "m_16\\servtruck.txr"
    } else {
        "m_16\\upgradet.txr"
    };
    dl.image_native(
        UiImageRef::esc16(base_tex),
        (x + 17.0) * ps,
        (y + 722.0) * ps,
        ps,
        false,
        true,
    );

    if on(3) != 0 {
        draw_msk(dl, 117.0, 809.0, "m_16\\up_susp_1.msk");
    }
    if g.ramp_16216 >= RAMP_ON && on(4) != 0 {
        draw_msk(dl, 44.0, 791.0, "m_16\\up_vbrake_1.msk");
    }
    if on(5) != 0 {
        draw_msk(dl, 47.0, 792.0, "m_16\\up_ebrake_1.msk");
    }
    if on(6) != 0 {
        draw_msk(dl, 27.0, 742.0, "m_16\\up_shassis_1.msk");
    }
    if on(7) != 0 {
        draw_msk(dl, 28.0, 755.0, "m_16\\up_glass_1.msk");
    }
    if on(17) != 0 {
        draw_msk(dl, 24.0, 786.0, "m_16\\up_hlights_1.msk");
    }
    if g.ramp_16060 >= RAMP_ON && on(0) != 0 {
        draw_msk(dl, 33.0, 809.0, "m_16\\up_engine_1.msk");
    }
    if on(1) != 0 {
        draw_msk(dl, 61.0, 809.0, "m_16\\up_oil_1.msk");
    }
    if on(18) != 0 {
        draw_msk(dl, 61.0, 734.0, "m_16\\up_snorkel_1.msk");
    }
    if g.ramp_16164 >= RAMP_ON && (on(9) == 1 || on(9) == 2) {
        draw_msk(dl, 41.0, 786.0, "m_16\\up_tire_1.msk");
        draw_msk(dl, 103.0, 786.0, "m_16\\up_tire_1.msk");
        draw_msk(dl, 126.0, 786.0, "m_16\\up_tire_1.msk");
    }
    if on(13) != 0 {
        draw_msk(dl, 71.0, 785.0, "m_16\\up_ftank_1.msk");
    }
    if on(2) != 0 {
        draw_msk(dl, 117.0, 726.0, "m_16\\up_abs_1.msk");
    }
    if on(15) != 0 {
        draw_msk(dl, 21.0, 747.0, "m_16\\up_radar_1.msk");
    }
    if on(16) != 0 {
        draw_msk(dl, 117.0, 754.0, "m_16\\up_stealth_1.msk");
    }
    if on(10) != 0 {
        draw_msk(dl, 89.0, 754.0, "m_16\\up_scan_1.msk");
    }
    if on(12) != 0 {
        draw_msk(dl, 89.0, 809.0, "m_16\\up_fire_1.msk");
    }
    if on(8) != 0 {
        draw_msk(dl, 89.0, 726.0, "m_16\\up_navig_1.msk");
    }
    if on(11) != 0 {
        draw_msk(dl, 38.0, 737.0, "m_16\\up_signal_1.msk");
    }

    // Damage/warning `_0.msk` overlays (`helicopter.cpp:1892-1910`)
    if g.ramp_16060 < RAMP_LOW {
        draw_msk(dl, 33.0, 809.0, "m_16\\up_engine_0.msk");
    }
    if g.ramp_16216 < RAMP_ON {
        draw_msk(dl, 44.0, 791.0, "m_16\\up_vbrake_0.msk");
    }
    if (g.flags_15508 & 3) != 0 {
        draw_msk(dl, 41.0, 786.0, "m_16\\up_tire_0.msk");
    }
    if (g.flags_15508 & 12) != 0 {
        draw_msk(dl, 103.0, 786.0, "m_16\\up_tire_0.msk");
    }
    if (g.flags_15508 & 48) != 0 {
        draw_msk(dl, 126.0, 786.0, "m_16\\up_tire_0.msk");
    }
    if g.i15504 > 0 {
        draw_msk(dl, 34.0, 773.0, "m_16\\up_transmiss_0.msk");
    }
    if g.i15512 > 0 {
        draw_msk(dl, 34.0, 763.0, "m_16\\up_wheel_0.msk");
    }
    if g.sum_abs9 > 3 {
        draw_msk(dl, 27.0, 742.0, "m_16\\up_shassis_0.msk");
    }
    if g.has_input {
        draw_msk(dl, 24.0, 786.0, "m_16\\up_hlights_0.msk");
    }
}
