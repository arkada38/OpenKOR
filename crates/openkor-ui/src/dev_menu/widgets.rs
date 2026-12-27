//! Pure-Rust immediate-mode widgets and profiler chart primitives for `dev_menu`.

use crate::draw_list::{TextAlign, UiColor, UiDrawList, UiFontId, UiRect};
use crate::hud::GpuTimelineSpan;

pub(crate) fn dm_button(dl: &mut UiDrawList, r: UiRect, label: &str, active: bool, hot: bool) {
    let bg = match (active, hot) {
        (true, true) => UiColor::rgba(58, 128, 198, 245),
        (true, false) => UiColor::rgba(42, 102, 168, 235),
        (false, true) => UiColor::rgba(64, 72, 86, 240),
        (false, false) => UiColor::rgba(40, 45, 54, 230),
    };
    let border = if active {
        UiColor::rgba(110, 185, 255, 255)
    } else if hot {
        UiColor::rgba(130, 145, 170, 255)
    } else {
        UiColor::rgba(75, 84, 100, 220)
    };
    dl.panel(r, bg, border);
    dl.text_clipped(
        UiFontId::Mono8x16,
        r.x + r.w * 0.5,
        r.y + (r.h - 16.0) * 0.5,
        1.0,
        UiColor::rgba(240, 244, 250, 255),
        TextAlign::Center,
        (r.w - 6.0).max(8.0),
        label,
    );
}

/// Compact A/B toggle pill (`enabled == true` = normal green-accent, `false` = bypassed amber/red).
pub(crate) fn dm_toggle_pill(
    dl: &mut UiDrawList,
    r: UiRect,
    label: &str,
    enabled: bool,
    hot: bool,
) {
    let bg = match (enabled, hot) {
        (true, true) => UiColor::rgba(36, 76, 56, 240),
        (true, false) => UiColor::rgba(28, 56, 44, 230),
        (false, true) => UiColor::rgba(128, 54, 48, 245),
        (false, false) => UiColor::rgba(96, 40, 38, 235),
    };
    let border = if enabled {
        UiColor::rgba(78, 185, 120, 235)
    } else {
        UiColor::rgba(235, 112, 92, 245)
    };
    dl.panel(r, bg, border);
    let prefix = if enabled { "+" } else { "x" };
    dl.text_clipped(
        UiFontId::Mono8x16,
        r.x + 5.0,
        r.y + (r.h - 16.0) * 0.5,
        1.0,
        if enabled {
            UiColor::rgba(220, 248, 230, 255)
        } else {
            UiColor::rgba(255, 210, 200, 255)
        },
        TextAlign::Left,
        (r.w - 8.0).max(8.0),
        format!("{prefix} {label}"),
    );
}

pub(crate) fn dm_checkbox(dl: &mut UiDrawList, r: UiRect, label: &str, checked: bool, hot: bool) {
    let box_y = r.y + ((r.h - 16.0) * 0.5).max(1.0);
    let box_r = UiRect::new(r.x, box_y, 16.0, 16.0);
    let bg = if hot {
        UiColor::rgba(52, 58, 70, 240)
    } else {
        UiColor::rgba(30, 34, 42, 240)
    };
    let border = if checked {
        UiColor::rgba(90, 185, 255, 255)
    } else {
        UiColor::rgba(95, 105, 122, 220)
    };
    dl.panel(box_r, bg, border);
    if checked {
        dl.rect(
            UiRect::new(box_r.x + 3.0, box_r.y + 3.0, 10.0, 10.0),
            UiColor::rgba(75, 195, 120, 255),
        );
    }
    dl.text_clipped(
        UiFontId::Mono8x16,
        r.x + 22.0,
        r.y + (r.h - 16.0) * 0.5,
        1.0,
        if hot {
            UiColor::WHITE
        } else {
            UiColor::rgba(222, 228, 238, 255)
        },
        TextAlign::Left,
        (r.w - 24.0).max(8.0),
        label,
    );
}

pub(crate) fn dm_slider(
    dl: &mut UiDrawList,
    (x, y, w): (f32, f32, f32),
    label: &str,
    value_str: &str,
    frac: f32,
    hot: bool,
) {
    dl.text(
        UiFontId::Mono8x16,
        x,
        y,
        1.0,
        UiColor::rgba(210, 218, 230, 255),
        TextAlign::Left,
        label,
    );
    dl.text(
        UiFontId::Mono8x16,
        x + w,
        y,
        1.0,
        UiColor::rgba(125, 205, 255, 255),
        TextAlign::Right,
        value_str,
    );
    let tr = UiRect::new(x, y + 18.0, w, 14.0);
    let border = if hot {
        UiColor::rgba(120, 185, 255, 255)
    } else {
        UiColor::rgba(72, 80, 96, 220)
    };
    dl.panel(tr, UiColor::rgba(26, 30, 38, 240), border);
    let fill_w = (tr.w - 2.0) * frac.clamp(0.0, 1.0);
    if fill_w > 0.5 {
        dl.rect(
            UiRect::new(tr.x + 1.0, tr.y + 1.0, fill_w, tr.h - 2.0),
            UiColor::rgba(52, 132, 205, 240),
        );
    }
}

pub(crate) fn dm_editbox(
    dl: &mut UiDrawList,
    r: UiRect,
    text: &str,
    active: bool,
    hot: bool,
    caret_on: bool,
) {
    let bg = if active {
        UiColor::rgba(20, 26, 36, 250)
    } else {
        UiColor::rgba(28, 32, 40, 235)
    };
    let border = if active {
        UiColor::rgba(95, 185, 255, 255)
    } else if hot {
        UiColor::rgba(120, 130, 150, 235)
    } else {
        UiColor::rgba(70, 78, 92, 220)
    };
    dl.panel(r, bg, border);
    let display = if active && caret_on {
        format!("{text}|")
    } else {
        text.to_owned()
    };
    dl.text_clipped(
        UiFontId::Mono8x16,
        r.x + 6.0,
        r.y + (r.h - 16.0) * 0.5,
        1.0,
        UiColor::rgba(245, 248, 255, 255),
        TextAlign::Left,
        (r.w - 10.0).max(8.0),
        display,
    );
}

/// Thin vertical scrollbar track + thumb inside the right edge of a scrollable list box.
pub(crate) fn dm_scrollbar(
    dl: &mut UiDrawList,
    box_rect: UiRect,
    scroll: usize,
    vis_rows: usize,
    total_rows: usize,
) {
    if total_rows <= vis_rows || box_rect.h < 20.0 {
        return;
    }
    let track = UiRect::new(
        box_rect.x + box_rect.w - 6.0,
        box_rect.y + 2.0,
        4.0,
        (box_rect.h - 4.0).max(8.0),
    );
    dl.rect(track, UiColor::rgba(30, 35, 44, 210));
    let thumb_h = ((vis_rows as f32 / total_rows as f32) * track.h)
        .clamp(12.0, track.h)
        .floor();
    let max_scroll = total_rows.saturating_sub(vis_rows).max(1);
    let frac = (scroll.min(max_scroll) as f32) / (max_scroll as f32);
    let thumb_y = track.y + frac * (track.h - thumb_h);
    dl.rect(
        UiRect::new(track.x, thumb_y, track.w, thumb_h),
        UiColor::rgba(110, 165, 230, 235),
    );
}

/// Bottom-right diagonal corner resize grip indicator.
pub(crate) fn dm_resize_grip(dl: &mut UiDrawList, grip: UiRect, active: bool, hot: bool) {
    let col = if active {
        UiColor::rgba(130, 210, 255, 255)
    } else if hot {
        UiColor::rgba(160, 190, 230, 240)
    } else {
        UiColor::rgba(92, 114, 145, 200)
    };
    for step in [4.0_f32, 8.0, 12.0] {
        dl.line(
            grip.x + grip.w - step,
            grip.y + grip.h - 1.0,
            grip.x + grip.w - 1.0,
            grip.y + grip.h - step,
            1.5,
            col,
        );
    }
}

/// Rolling frametime sparkline/bar chart with `16.7 ms` (60 FPS) and `8.3 ms` (120 FPS) guides.
pub(crate) fn dm_frametime_graph(
    dl: &mut UiDrawList,
    box_rect: UiRect,
    frame_ms: &[f32],
    gpu_ms: &[f32],
) {
    dl.panel(
        box_rect,
        UiColor::rgba(14, 17, 24, 240),
        UiColor::rgba(62, 74, 94, 230),
    );
    let inner = box_rect.inset(3.0);
    if inner.w < 16.0 || inner.h < 16.0 {
        return;
    }

    let peak_sample = frame_ms
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f32, f32::max);
    let scale_max = if peak_sample <= 18.0 {
        22.0
    } else if peak_sample <= 36.0 {
        40.0
    } else {
        (peak_sample * 1.15).min(100.0)
    };

    // Horizontal reference guides: 16.67 ms (60 FPS) and 8.33 ms (120 FPS).
    for (target_ms, col, tag) in [
        (16.67_f32, UiColor::rgba(220, 175, 60, 120), "60"),
        (8.33_f32, UiColor::rgba(80, 195, 130, 100), "120"),
    ] {
        if target_ms < scale_max {
            let gy = inner.y + inner.h - (target_ms / scale_max) * inner.h;
            dl.line(inner.x, gy, inner.x + inner.w, gy, 1.0, col);
            dl.text(
                UiFontId::Mono8x16,
                inner.x + inner.w - 2.0,
                (gy - 14.0).max(inner.y),
                1.0,
                col,
                TextAlign::Right,
                tag,
            );
        }
    }

    if frame_ms.is_empty() {
        dl.text_clipped(
            UiFontId::Mono8x16,
            inner.x + 6.0,
            inner.y + (inner.h - 16.0) * 0.5,
            1.0,
            UiColor::rgba(145, 160, 180, 255),
            TextAlign::Left,
            inner.w - 12.0,
            "(Сбор истории кадров...)",
        );
        return;
    }

    let max_bars = (inner.w / 2.0).floor().max(1.0) as usize;
    let start_idx = frame_ms.len().saturating_sub(max_bars);
    let slice = &frame_ms[start_idx..];
    let gpu_slice = if gpu_ms.len() >= frame_ms.len() {
        &gpu_ms[start_idx..]
    } else {
        &[]
    };
    let bar_w = (inner.w / slice.len().max(1) as f32).max(1.0);

    for (i, &ms) in slice.iter().enumerate() {
        let clamped = ms.clamp(0.0, scale_max);
        let h = (clamped / scale_max) * inner.h;
        if h < 0.5 {
            continue;
        }
        let x = inner.x + i as f32 * bar_w;
        let color = if ms > 22.0 {
            UiColor::rgba(235, 78, 78, 225)
        } else if ms > 16.8 {
            UiColor::rgba(240, 178, 56, 225)
        } else {
            UiColor::rgba(76, 178, 240, 215)
        };
        dl.rect(
            UiRect::new(x, inner.y + inner.h - h, (bar_w - 0.4).max(1.0), h),
            color,
        );

        if let Some(&gms) = gpu_slice.get(i)
            && gms.is_finite()
            && gms > 0.05
        {
            let gh = (gms.clamp(0.0, scale_max) / scale_max) * inner.h;
            let gy = inner.y + inner.h - gh;
            dl.rect(
                UiRect::new(x, gy, bar_w.max(1.0), 1.5),
                UiColor::rgba(120, 245, 160, 240),
            );
        }
    }
}

/// Horizontal stacked bar showing proportional durations across labeled segments.
pub(crate) fn dm_stacked_bar(
    dl: &mut UiDrawList,
    bar_rect: UiRect,
    segments: &[(&str, f32, UiColor)],
) {
    dl.panel(
        bar_rect,
        UiColor::rgba(18, 22, 30, 240),
        UiColor::rgba(65, 76, 94, 220),
    );
    let inner = bar_rect.inset(1.0);
    let total: f32 = segments
        .iter()
        .map(|(_, v, _)| if v.is_finite() { v.max(0.0) } else { 0.0 })
        .sum();
    if total <= 1.0e-4 || inner.w <= 2.0 {
        return;
    }
    let mut x = inner.x;
    for &(_, val, color) in segments {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let w = ((val / total) * inner.w).min(inner.x + inner.w - x);
        if w >= 1.0 {
            dl.rect(UiRect::new(x, inner.y, w, inner.h), color);
            x += w;
        }
    }
}

/// Deterministic pass color mapping for GPU timeline lane bars.
pub(crate) fn gpu_pass_color(label: &str) -> UiColor {
    match label {
        "LightCull" => UiColor::rgba(165, 130, 240, 235),
        "ShadowCSM" | "ShadowSpot" => UiColor::rgba(225, 155, 65, 235),
        "EnvProbe" => UiColor::rgba(95, 195, 220, 235),
        "SideMirror" => UiColor::rgba(80, 165, 240, 235),
        "Prepass" | "DepthResolve" => UiColor::rgba(135, 170, 210, 235),
        "GTAO" => UiColor::rgba(190, 115, 225, 235),
        "SceneHDR" => UiColor::rgba(75, 198, 128, 235),
        "SSR" => UiColor::rgba(60, 215, 210, 235),
        "PostSsr1x" => UiColor::rgba(240, 195, 70, 235),
        "Cab3D" => UiColor::rgba(240, 115, 95, 235),
        "Bloom" | "FXAA" | "Resolve" | "Resolve+UI" | "LdrUI" => UiColor::rgba(155, 220, 120, 235),
        _ => UiColor::rgba(140, 165, 200, 230),
    }
}

/// Renders normalized GPU timeline intervals across a two-track lane (alternating rows so
/// overlapping TBDR spans are visibly distinct).
pub(crate) fn dm_gpu_timeline_lane(
    dl: &mut UiDrawList,
    lane_rect: UiRect,
    wall_ms: Option<f32>,
    spans: &[GpuTimelineSpan],
) {
    dl.panel(
        lane_rect,
        UiColor::rgba(14, 17, 24, 240),
        UiColor::rgba(62, 74, 94, 230),
    );
    let inner = lane_rect.inset(2.0);
    let Some(wall) = wall_ms else {
        dl.text_clipped(
            UiFontId::Mono8x16,
            inner.x + 6.0,
            inner.y,
            1.0,
            UiColor::rgba(155, 168, 188, 255),
            TextAlign::Left,
            (inner.w - 12.0).max(16.0),
            "GPU: N/A (TIMESTAMP_QUERY не поддерживается адаптером или ожидает кадр)",
        );
        return;
    };
    let wall_us = (wall * 1000.0).max(1.0);
    let sub_h = (inner.h * 0.5).max(4.0);
    for (idx, span) in spans.iter().enumerate() {
        if !span.start_us.is_finite() || !span.dur_us.is_finite() || span.dur_us <= 0.0 {
            continue;
        }
        let x0 = inner.x + (span.start_us / wall_us).clamp(0.0, 1.0) * inner.w;
        let w = ((span.dur_us / wall_us) * inner.w)
            .max(2.0)
            .min(inner.x + inner.w - x0);
        let y0 = inner.y + if idx % 2 == 0 { 0.0 } else { sub_h };
        let col = gpu_pass_color(&span.label);
        dl.rect(UiRect::new(x0, y0, w, (sub_h - 1.0).max(2.0)), col);
    }
}
