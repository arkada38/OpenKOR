use openkor_math::Vec3;

use super::{BackdropBandColor, BackdropFillBand, BackdropSliceCmd, BackdropStrip, SkyPlacement};

const TWO_PI_BACKDROP: f64 = f64::from_bits(0x4019_21fb_4d12_d84a);
const BACKDROP_TILT_EPS: f64 = f64::from_bits(0x3f50_624d_d2f1_a9fc); // 0.001
const SKY_FAR_CLIP: f64 = 30_000.0;

/// Computes sky-dome switch selection, vertical parallax translation, `far_z = 30000.0`,
/// and disabled fog matching `View_RenderRoom` (`src/engine/framework.cpp:4570-4588`).
#[must_use]
pub fn compute_sky_placement(
    camera_pos: Vec3,
    camera_sky_idx: i32,
    room_sky_override: Option<i32>,
    sky_zb: f64,
    sky_fun: f64,
) -> SkyPlacement {
    let eff_sky = room_sky_override.unwrap_or(camera_sky_idx);
    let active_switch_slot = if camera_sky_idx >= 0 { eff_sky + 1 } else { 0 };
    let z = ((f64::from(camera_pos.z) - sky_zb) * sky_fun + sky_zb) as f32;
    SkyPlacement {
        active_switch_slot,
        world_translation: Vec3::new(camera_pos.x, camera_pos.y, z),
        far_z: SKY_FAR_CLIP,
        fog_enabled: false,
    }
}

/// Computes horizon backdrop strips and top/bottom solid fill bands matching
/// `Backdrop_Place` + `Backdrop_Draw` (`src/engine/clusters.cpp:992-1058, 1682-1718`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compute_backdrop_strips(
    surface_width: i32,
    surface_height: i32,
    tex_width: i32,
    tex_height: i32,
    fov_w: f32,
    fov_h: f32,
    yaw: f32,
    pitch_scale: f32,
    roll_tilt: f32,
    sky_y_offset: f64,
    top_fill: i32,
    bottom_fill: i32,
) -> Vec<BackdropStrip> {
    if surface_width <= 0 || surface_height <= 0 || tex_width <= 0 || tex_height <= 0 {
        return Vec::new();
    }
    let av = (f64::from(fov_h) * 0.5).atan2(1.0);
    let ah = (f64::from(fov_w) * 0.5).atan2(1.0);
    if av.abs() <= 1e-9 || ah.abs() <= 1e-9 {
        return Vec::new();
    }
    let hs = f64::from(surface_height) * f64::from(pitch_scale);
    let y = (hs / (ah + ah) + f64::from(surface_height / 2) + sky_y_offset) as f32;
    let mut ang = f64::from(-yaw);
    if ang < 0.0 {
        ang += TWO_PI_BACKDROP;
    }
    let x = (f64::from(surface_width) * ang / (av + av)) as i32;
    let rem = x % tex_width;
    let half = surface_width / 2;

    let mut w = if f64::from(roll_tilt).abs() < BACKDROP_TILT_EPS {
        half
    } else {
        let tan_t = f64::from(roll_tilt).sin() / f64::from(roll_tilt).cos();
        let mut raw =
            (3.0 * f64::from(surface_width) / (tan_t * f64::from(surface_height) * 4.0)) as i32;
        if (0..4).contains(&raw) {
            raw = 4;
        } else if (-3..=0).contains(&raw) {
            raw = -4;
        }
        raw.clamp(-half, half)
    };
    let col = half;

    let mut dir = if w > 0 {
        1
    } else {
        w = -w;
        -1
    };
    if w <= 0 {
        w = 1;
    }
    if w >= col {
        dir = 0;
    }

    let off0 = rem;
    let mut out = Vec::new();

    if col < surface_width {
        let mut off = off0 - half + col;
        let mut yi = y as i32;
        let mut c = col;
        while c < surface_width {
            out.push(build_backdrop_strip(
                surface_height,
                tex_width,
                tex_height,
                off,
                w,
                c,
                yi,
                top_fill,
                bottom_fill,
            ));
            c += w;
            off += w;
            yi += dir;
        }
    }

    let mut yi = (y - dir as f32) as i32;
    let mut c = half - w;
    let mut n = c + w;
    if n > 0 {
        let mut off = off0 - half + c;
        while n > 0 {
            out.push(build_backdrop_strip(
                surface_height,
                tex_width,
                tex_height,
                off,
                w,
                c,
                yi,
                top_fill,
                bottom_fill,
            ));
            n -= w;
            c -= w;
            off -= w;
            yi -= dir;
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn build_backdrop_strip(
    dst_h: i32,
    tw: i32,
    th: i32,
    off: i32,
    w: i32,
    x: i32,
    bottom: i32,
    top: i32,
    bot: i32,
) -> BackdropStrip {
    let r = off % tw;
    let y = bottom - th;
    let mut slices = Vec::with_capacity(2);

    if r < 0 {
        let rc0 = tw + r;
        let mut rc2 = tw - 1;
        if tw - 1 - rc0 > w {
            rc2 = rc0 + w - 1;
        }
        slices.push(BackdropSliceCmd {
            src_rect: [rc0, 0, rc2, th],
            dst_x: x,
            dst_y: y,
        });
        slices.push(BackdropSliceCmd {
            src_rect: [0, 0, r + w - 1, th],
            dst_x: x - r,
            dst_y: y,
        });
    } else if r + w > tw {
        slices.push(BackdropSliceCmd {
            src_rect: [r, 0, tw - 1, th],
            dst_x: x,
            dst_y: y,
        });
        slices.push(BackdropSliceCmd {
            src_rect: [0, 0, r - tw + w - 1, th],
            dst_x: tw - r + x,
            dst_y: y,
        });
    } else {
        slices.push(BackdropSliceCmd {
            src_rect: [r, 0, r + w - 1, th],
            dst_x: x,
            dst_y: y,
        });
    }

    let top_band = (top >= 0 && y > 0).then_some(BackdropFillBand {
        rect: [x, 0, x + w - 1, y - 1],
        color: if top != 0 {
            BackdropBandColor::Explicit(top)
        } else {
            BackdropBandColor::SampleTopLeft
        },
    });
    let bottom_band = (bot >= 0 && bottom < dst_h).then_some(BackdropFillBand {
        rect: [x, bottom, x + w - 1, dst_h],
        color: if bot != 0 {
            BackdropBandColor::Explicit(bot)
        } else {
            BackdropBandColor::SampleBottomLeft
        },
    });

    BackdropStrip {
        slices,
        top_band,
        bottom_band,
    }
}
