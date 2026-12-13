//! 4:3 letterbox rectangle computation and bidirectional client↔logical coordinate mapping.
//!
//! All client dimensions and pointer coordinates are in physical pixels (matching `winit`
//! `PhysicalSize`/`PhysicalPosition` and `wgpu` swapchain dimensions).

/// Signed integer pixel rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RectI32 {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Computes the centered aspect-preserving rectangle for `logical_w x logical_h` inside
/// `draw_w x draw_h` (exact parity with `Platform_VideoGetLetterboxRect`).
#[must_use]
pub fn letterbox_rect(draw_w: i32, draw_h: i32, logical_w: i32, logical_h: i32) -> RectI32 {
    let fw = if logical_w > 0 { logical_w } else { 800 };
    let fh = if logical_h > 0 { logical_h } else { 600 };
    let dw = if draw_w > 0 { draw_w } else { fw };
    let dh = if draw_h > 0 { draw_h } else { fh };

    let scale_x = dw as f32 / fw as f32;
    let scale_y = dh as f32 / fh as f32;
    let scale = scale_x.min(scale_y);

    let bw = ((fw as f32 * scale + 0.5) as i32).max(1);
    let bh = ((fh as f32 * scale + 0.5) as i32).max(1);
    let bx = (dw - bw) / 2;
    let by = (dh - bh) / 2;
    RectI32 {
        x: bx,
        y: by,
        width: bw,
        height: bh,
    }
}

/// Returns native aspect ratio `draw_w / draw_h`, or `4.0 / 3.0` when non-positive.
#[must_use]
pub fn native_aspect(draw_w: i32, draw_h: i32) -> f32 {
    if draw_w > 0 && draw_h > 0 {
        draw_w as f32 / draw_h as f32
    } else {
        4.0 / 3.0
    }
}

/// Logical canvas and 2D/3D viewport coordinate mapping state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewportState {
    pub logical_w: i32,
    pub logical_h: i32,
    pub full_viewport_3d: bool,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self {
            logical_w: 800,
            logical_h: 600,
            full_viewport_3d: false,
        }
    }
}

impl ViewportState {
    /// Returns the centered 4:3 (or logical-aspect) letterbox rectangle within `draw_w x draw_h`.
    #[must_use]
    pub fn letterbox_rect(&self, draw_w: i32, draw_h: i32) -> RectI32 {
        letterbox_rect(draw_w, draw_h, self.logical_w, self.logical_h)
    }

    /// Maps a physical-pixel client point `(win_x, win_y)` into clamped logical canvas
    /// coordinates `[0, logical_w - 1] x [0, logical_h - 1]`.
    #[must_use]
    pub fn map_client_to_logical(
        &self,
        win_x: i32,
        win_y: i32,
        client_w: i32,
        client_h: i32,
    ) -> (i32, i32) {
        let fw = self.logical_w;
        let fh = self.logical_h;
        if fw <= 0 || fh <= 0 {
            return (win_x, win_y);
        }
        let cw = if client_w > 0 { client_w } else { fw };
        let ch = if client_h > 0 { client_h } else { fh };
        if cw == fw && ch == fh {
            return (win_x, win_y);
        }

        let (mut lx, mut ly) = if self.full_viewport_3d {
            (
                (win_x as f32 * fw as f32) / cw as f32,
                (win_y as f32 * fh as f32) / ch as f32,
            )
        } else {
            let r = letterbox_rect(cw, ch, fw, fh);
            (
                ((win_x - r.x) as f32 * fw as f32) / r.width as f32,
                ((win_y - r.y) as f32 * fh as f32) / r.height as f32,
            )
        };

        lx = lx.clamp(0.0, (fw - 1) as f32);
        ly = ly.clamp(0.0, (fh - 1) as f32);
        (lx as i32, ly as i32)
    }

    /// Maps a logical canvas coordinate `(logic_x, logic_y)` into physical client pixels.
    #[must_use]
    pub fn map_logical_to_client(
        &self,
        logic_x: i32,
        logic_y: i32,
        client_w: i32,
        client_h: i32,
    ) -> (i32, i32) {
        let fw = self.logical_w;
        let fh = self.logical_h;
        if fw <= 0 || fh <= 0 {
            return (logic_x, logic_y);
        }
        let cw = if client_w > 0 { client_w } else { fw };
        let ch = if client_h > 0 { client_h } else { fh };
        if cw == fw && ch == fh {
            return (logic_x, logic_y);
        }

        if self.full_viewport_3d {
            (
                ((logic_x as f32 * cw as f32) / fw as f32 + 0.5) as i32,
                ((logic_y as f32 * ch as f32) / fh as f32 + 0.5) as i32,
            )
        } else {
            let r = letterbox_rect(cw, ch, fw, fh);
            (
                r.x + ((logic_x as f32 * r.width as f32) / fw as f32 + 0.5) as i32,
                r.y + ((logic_y as f32 * r.height as f32) / fh as f32 + 0.5) as i32,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_matches_widescreen_and_portrait_displays() {
        // 16:9 1920x1080 -> 1440x1080 at x=240
        assert_eq!(
            letterbox_rect(1920, 1080, 800, 600),
            RectI32 {
                x: 240,
                y: 0,
                width: 1440,
                height: 1080,
            }
        );
        // 21:9 3440x1440 -> 1920x1440 at x=760
        assert_eq!(
            letterbox_rect(3440, 1440, 800, 600),
            RectI32 {
                x: 760,
                y: 0,
                width: 1920,
                height: 1440,
            }
        );
        // Portrait mobile 1080x2400 -> 1080x810 at y=795
        assert_eq!(
            letterbox_rect(1080, 2400, 800, 600),
            RectI32 {
                x: 0,
                y: 795,
                width: 1080,
                height: 810,
            }
        );
    }

    #[test]
    fn client_logical_mapping_roundtrips_and_clamps_borders() {
        let vp = ViewportState {
            logical_w: 800,
            logical_h: 600,
            full_viewport_3d: false,
        };
        // Center point round-trip on 1920x1080
        let (wx, wy) = vp.map_logical_to_client(400, 300, 1920, 1080);
        assert_eq!((wx, wy), (960, 540));
        assert_eq!(vp.map_client_to_logical(wx, wy, 1920, 1080), (400, 300));

        // Pillarbox border clicks clamp into [0, logical - 1]
        assert_eq!(vp.map_client_to_logical(10, 540, 1920, 1080), (0, 300));
        assert_eq!(vp.map_client_to_logical(1910, 540, 1920, 1080), (799, 300));

        // Full-viewport 3D mode stretches edge-to-edge
        let vp3d = ViewportState {
            full_viewport_3d: true,
            ..vp
        };
        assert_eq!(
            vp3d.map_logical_to_client(400, 300, 3440, 1440),
            (1720, 720)
        );
        assert_eq!(
            vp3d.map_client_to_logical(1720, 720, 3440, 1440),
            (400, 300)
        );
        assert!((native_aspect(1920, 1080) - 16.0 / 9.0).abs() < 1e-5);
        assert!((native_aspect(0, 0) - 4.0 / 3.0).abs() < 1e-5);
    }
}
