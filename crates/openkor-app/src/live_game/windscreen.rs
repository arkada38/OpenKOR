use openkor_render::{RenderEngine, RenderError, SceneAssetBank, TextureId};
use openkor_scene::ClusterId;
use openkor_world::weather::{
    HALF_PI_RETAIL, WindscreenStepInput, step_flake, step_windscreen_kinematics,
    wiper_blade_segment,
};

/// Retail 3D cabin windshield raindrops & wipers state (`Weather_Update` / `Dial_Update` /
/// `Windscreen_Frame` / `Flake_Step` / `Gfx_MarkPixel`, `src/truck/helicopter.cpp:3935-4004`,
/// `weather.cpp:1832-2140`, `renderer.cpp:3866-3874`).
///
/// Kept purely in the presentation/live-session layer so stepping and rendering wipers/droplets
/// never perturbs deterministic `NativeWorldHost` Oracle v2 trajectories.
pub struct WindscreenRainState {
    /// Retail `hw->wipersOff` (`1` = OFF by default, `0` = ON; toggled by action `38` `W`).
    pub wipers_off: i32,
    /// Retail bitmask: `2` = raining, `4` = wiper sweeping, `8` = glass visible,
    /// `32` = drying fade active, `64` = dried.
    pub flags: i32,
    pub wiper_angle: f64,
    wiper_min: f64,
    wiper_dir: i32,
    wiper_done: i32,
    drop_accum: f64,
    splash_accum: f64,
    flake_dt_accum: f64,
    pub(super) dry_steps: i32,
    pub(super) frame_counter: u32,
    pub(super) flakes: Vec<(i32, i32)>,
    /// `256×256` 4-bit alpha nibble buffer (`0..=15`) matching retail ARGB4444 `txr\glass.txr`
    /// (`Gfx_MarkPixel` stamps `0xF` so Stage 1 `glass_env.txr` refracts the live scene at full strength).
    pub(super) alpha_buf: Box<[u8; Self::SURF_SIZE * Self::SURF_SIZE]>,
    rgba_buf: Vec<u8>,
    dirty: bool,
    rng: u32,
    /// Last `(env_tex, sim_frame_counter)` successfully captured into `glass_env.txr` (30 Hz cap).
    pub(super) last_env_capture: Option<(TextureId, u32)>,
}

impl Default for WindscreenRainState {
    fn default() -> Self {
        Self::new()
    }
}

impl WindscreenRainState {
    pub(super) const SURF_SIZE: usize = 256;
    const ENV_SIZE: usize = 128;
    const MAX_FLAKES: usize = 256;
    /// Exact retail `wiperMin` (`Wea_MakeDouble(2468160491, 3216983739) ≈ -0.3561945` rad).
    const RETAIL_WIPER_MIN: f64 = f64::from_bits(0xbfd6_cbad_9325_2ccb);
    /// Exact retail `g_wd64d0b8` wiper sweep angular step (`0.0031415926` rad ≈ `π / 1000`).
    const WIPER_CLEAR_STEP: f64 = f64::from_bits(0x3f69_bc65_af2d_ebd1);
    const RAIN_RATE: f64 = 20.0;

    #[must_use]
    pub fn new() -> Self {
        Self {
            wipers_off: 1,
            flags: 64,
            wiper_angle: HALF_PI_RETAIL,
            wiper_min: Self::RETAIL_WIPER_MIN,
            wiper_dir: 1,
            wiper_done: 1,
            drop_accum: 0.0,
            splash_accum: 0.0,
            flake_dt_accum: 0.0,
            dry_steps: 0,
            frame_counter: 0,
            flakes: Vec::with_capacity(Self::MAX_FLAKES),
            alpha_buf: vec![0u8; Self::SURF_SIZE * Self::SURF_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!("exact 256x256 buffer")),
            rgba_buf: vec![0u8; Self::SURF_SIZE * Self::SURF_SIZE * 4],
            dirty: true,
            rng: 0x5749_5045,
            last_env_capture: None,
        }
    }

    pub fn reset(&mut self) {
        self.wipers_off = 1;
        self.flags = 64;
        self.wiper_angle = HALF_PI_RETAIL;
        self.wiper_dir = 1;
        self.wiper_done = 1;
        self.drop_accum = 0.0;
        self.splash_accum = 0.0;
        self.flake_dt_accum = 0.0;
        self.dry_steps = 0;
        self.frame_counter = 0;
        self.flakes.clear();
        self.alpha_buf.fill(0);
        self.rgba_buf.fill(0);
        self.dirty = true;
        self.last_env_capture = None;
    }

    /// Toggles wipers ON/OFF (`wipersOff ^= 1`, action `38` `W`).
    pub fn toggle_wipers(&mut self) {
        self.wipers_off ^= 1;
    }

    /// Returns `true` when `GlassKey` slot `1` should be visible on the 3D cabin windshield.
    #[must_use]
    pub const fn show_glass(&self) -> bool {
        (self.flags & 8) != 0
    }

    /// Returns `true` once `glass_env.txr` has been seeded with at least one valid forward-view
    /// refraction capture (preventing unseeded black refraction when rain begins while looking
    /// rearward inside a 360° cabin, Deviation DEV-046).
    #[must_use]
    pub const fn has_env_capture(&self) -> bool {
        self.last_env_capture.is_some()
    }

    /// Returns local Y-axis wiper rotation in radians (`wiper_angle - π/2`, `Dial_Update`).
    #[must_use]
    pub fn wiper_rot_y(&self) -> f32 {
        (self.wiper_angle - HALF_PI_RETAIL) as f32
    }

    /// Count of currently non-zero raindrop pixels on the `256×256` windshield buffer.
    #[must_use]
    pub fn wet_pixel_count(&self) -> usize {
        self.alpha_buf.iter().filter(|&&a| a > 0).count()
    }

    #[inline]
    fn next_rand(&mut self) -> i32 {
        self.rng = self.rng.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((self.rng >> 16) & 0x7FFF) as i32
    }

    #[inline]
    fn stamp_glass_pixel(alpha_buf: &mut [u8], dirty: &mut bool, x: i32, y: i32, alpha_nibble: u8) {
        if alpha_nibble == 0
            || !(0..Self::SURF_SIZE as i32).contains(&x)
            || !(0..Self::SURF_SIZE as i32).contains(&y)
        {
            return;
        }
        let idx = (y as usize) * Self::SURF_SIZE + (x as usize);
        if alpha_nibble > alpha_buf[idx] {
            alpha_buf[idx] = alpha_nibble;
            *dirty = true;
        }
    }

    /// Marks a raindrop or running streak on the `256×256` alpha mask (`Gfx_MarkPixel`,
    /// `src/engine/renderer.cpp:3866-3874`):
    /// Deviation DEV-040: stationary drops (`large == true`) stamp a soft rounded `3×4` teardrop
    /// bead (`15` core, `10` side/top rim, `6` lower tail) while running streaks stamp `1×1`
    /// rivulets and wiper clearing remains 100% intact.
    pub(super) fn mark_droplet(&mut self, cx: i32, cy: i32, large: bool) {
        Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx, cy, 15);
        if large {
            Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx, cy - 1, 10);
            Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx - 1, cy, 10);
            Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx + 1, cy, 10);
            Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx, cy + 1, 15);
            Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx - 1, cy + 1, 10);
            Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx + 1, cy + 1, 10);
            Self::stamp_glass_pixel(&mut *self.alpha_buf, &mut self.dirty, cx, cy + 2, 6);
        }
    }

    /// Rebuilds the `256×256` sRGB `rgba_buf` from `alpha_buf` using local 4-neighbor height
    /// gradients: neutral body `[186, 190, 194]` (`~0.50` linear -> `1.0x` when modulated by `2.0x`),
    /// upper-left specular meniscus `[242, 248, 255]`, and lower-right refractive shadow rim
    /// `[146, 158, 172]` (Deviation DEV-040).
    pub(super) fn rebuild_rgba_from_alpha(&mut self) {
        let sz = Self::SURF_SIZE;
        let buf = &*self.alpha_buf;
        for y in 0..sz {
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(sz - 1);
            let row = y * sz;
            let row_u = ym1 * sz;
            let row_d = yp1 * sz;
            for x in 0..sz {
                let i = row + x;
                let nib = buf[i];
                let off = i * 4;
                if nib == 0 {
                    self.rgba_buf[off] = 186;
                    self.rgba_buf[off + 1] = 190;
                    self.rgba_buf[off + 2] = 194;
                    self.rgba_buf[off + 3] = 0;
                    continue;
                }
                let xm1 = x.saturating_sub(1);
                let xp1 = (x + 1).min(sz - 1);
                let gx = i32::from(buf[row + xp1]) - i32::from(buf[row + xm1]);
                let gy = i32::from(buf[row_d + x]) - i32::from(buf[row_u + x]);
                // Upper-left edge of a raised droplet has `right > left` and `down > up` (`gx + gy > 0`);
                // lower-right edge has `gx + gy < 0`.
                let s = ((gx + gy) as f32 / 30.0).clamp(-1.0, 1.0);
                let (r, g, b) = if s >= 0.0 {
                    (
                        (186.0 + (242.0 - 186.0) * s).round() as u8,
                        (190.0 + (248.0 - 190.0) * s).round() as u8,
                        (194.0 + (255.0 - 194.0) * s).round() as u8,
                    )
                } else {
                    let t = -s;
                    (
                        (186.0 + (146.0 - 186.0) * t).round() as u8,
                        (190.0 + (158.0 - 190.0) * t).round() as u8,
                        (194.0 + (172.0 - 194.0) * t).round() as u8,
                    )
                };
                self.rgba_buf[off] = r;
                self.rgba_buf[off + 1] = g;
                self.rgba_buf[off + 2] = b;
                self.rgba_buf[off + 3] = nib.saturating_mul(17);
            }
        }
    }

    /// Read-only view of the shaded `256×256` RGBA8 buffer (for tests).
    #[cfg(test)]
    #[must_use]
    pub(super) fn rgba_buf(&self) -> &[u8] {
        &self.rgba_buf
    }

    pub(super) fn clear_blade_line(&mut self, mut x0: i32, mut y0: i32, x1: i32, y1: i32) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        loop {
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let px = x0 + ox;
                    let py = y0 + oy;
                    if (0..Self::SURF_SIZE as i32).contains(&px)
                        && (0..Self::SURF_SIZE as i32).contains(&py)
                    {
                        let idx = (py as usize) * Self::SURF_SIZE + (px as usize);
                        if self.alpha_buf[idx] != 0 {
                            self.alpha_buf[idx] = 0;
                            self.dirty = true;
                        }
                    }
                }
            }
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = err * 2;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    /// Advances wiper kinematics, raindrop spawns/streaks, wiper clearing, and dry fade for one tick.
    /// Returns `true` when `"wipersSound"` should play at the start of a new cab wiper stroke.
    pub fn step(
        &mut self,
        dt: f64,
        wave: f32,
        under_roof: bool,
        car_z: f32,
        speed_mps: f32,
        in_cab_view: bool,
    ) -> bool {
        let dt = dt.clamp(0.0, 0.1);
        self.frame_counter = self.frame_counter.wrapping_add(1);

        // Retail `Weather_Update` (`src/truck/helicopter.cpp:4000`): snow altitude cutoff is
        // `m[11] < 470.0` with no `> 0.0` lower bound (valley roads can sit near/below z = 0).
        let raining_now = wave >= 0.7 && !under_roof && car_z < 470.0;
        if raining_now {
            self.flags |= 2 | 8;
            self.flags &= !(32 | 64);
            self.dry_steps = 0;
        } else {
            self.flags &= !2;
            if (self.flags & 8) != 0 && (self.flags & 32) == 0 {
                // Retail `Obj5a58c0_Start` (`weather.cpp:161-167`): dry windshield over 100 steps.
                self.flags |= 32;
                self.dry_steps = 100;
            }
        }

        let mut play_wiper_sound = false;
        if self.wiper_done != 0 {
            if self.wipers_off != 0 {
                self.flags &= !4;
            } else {
                self.flags |= 4;
                if in_cab_view {
                    play_wiper_sound = true;
                }
            }
            self.wiper_done = 0;
        }

        let out = step_windscreen_kinematics(&WindscreenStepInput {
            dt,
            flags: self.flags as u32,
            wiper_angle: self.wiper_angle,
            wiper_min: self.wiper_min,
            wiper_dir: self.wiper_dir,
            wiper_done: self.wiper_done,
            active_drops: self.flakes.len() as i32,
            has_surfaces: true,
            rain_rate: Self::RAIN_RATE,
            speed: f64::from(speed_mps.abs()),
            drop_accum: self.drop_accum,
            splash_accum: self.splash_accum,
        });
        self.wiper_angle = out.wiper_angle;
        self.wiper_dir = out.wiper_dir;
        self.wiper_done = out.wiper_done;
        self.drop_accum = out.drop_accum;
        self.splash_accum = out.splash_accum;

        for _ in 0..out.drop_spawns.min(48) {
            let x = self.next_rand() % (Self::SURF_SIZE as i32);
            let y = self.next_rand() % (Self::SURF_SIZE as i32);
            self.mark_droplet(x, y, true);
        }
        for _ in 0..out.splash_spawns.min(32) {
            if self.flakes.len() >= Self::MAX_FLAKES {
                break;
            }
            let x = 1 + (self.next_rand() % ((Self::SURF_SIZE as i32) - 2));
            let y = self.next_rand() % (Self::SURF_SIZE as i32);
            self.mark_droplet(x, y, false);
            self.flakes.push((x, y));
        }

        // Step running streaks (`Flake_Step`, `weather.cpp:2112-2140`) at retail ~16 Hz cadence
        // (`dt >= 0.06s`) so integer `dy = (dt * 50.0) as i32` falls 3 px downward per step
        // instead of truncating to 0 at 60 Hz fixed sim dt.
        self.flake_dt_accum += dt;
        if self.flake_dt_accum >= 0.06 {
            let fdt = self.flake_dt_accum;
            self.flake_dt_accum = 0.0;
            let wind = speed_mps.abs().min(45.0);
            let mut next_flakes = Vec::with_capacity(self.flakes.len());
            let old_flakes = std::mem::take(&mut self.flakes);
            for (fx, fy) in old_flakes {
                let r8 = self.next_rand() % 8;
                let step = step_flake(
                    fdt,
                    fx,
                    fy,
                    Self::SURF_SIZE as i32,
                    Self::SURF_SIZE as i32,
                    wind,
                    r8,
                );
                for [tx, ty] in step.trail {
                    self.mark_droplet(tx, ty, false);
                }
                if step.alive {
                    next_flakes.push((step.new_x, step.new_y));
                }
            }
            self.flakes = next_flakes;
        }

        if (self.flags & 4) != 0 {
            let mut a = out.old_angle;
            let target = self.wiper_angle;
            let step = if target >= a {
                Self::WIPER_CLEAR_STEP
            } else {
                -Self::WIPER_CLEAR_STEP
            };
            let steps =
                (((target - a).abs() / Self::WIPER_CLEAR_STEP).ceil() as usize).clamp(1, 256);
            for _ in 0..steps {
                let seg = wiper_blade_segment(a, 64, 234, 61, 190);
                self.clear_blade_line(seg[0], seg[1], seg[2], seg[3]);
                a += step;
                if (step > 0.0 && a >= target) || (step < 0.0 && a <= target) {
                    break;
                }
            }
            let seg = wiper_blade_segment(target, 64, 234, 61, 190);
            self.clear_blade_line(seg[0], seg[1], seg[2], seg[3]);
            self.flakes.retain(|&(fx, fy)| {
                (0..Self::SURF_SIZE as i32).contains(&fx)
                    && (0..Self::SURF_SIZE as i32).contains(&fy)
                    && self.alpha_buf[(fy as usize) * Self::SURF_SIZE + (fx as usize)] > 0
            });
        }

        // Retail `Windscreen_Frame` (`weather.cpp:2010-2030`): drops accumulate while raining
        // until wiped by the wipers, and dry only once rain stops or under a roof (`flags & 32`).
        if (self.flags & 32) != 0 && self.frame_counter.is_multiple_of(5) {
            let mut any_left = false;
            for a in self.alpha_buf.iter_mut() {
                if *a > 0 {
                    *a -= 1;
                    if *a > 0 {
                        any_left = true;
                    }
                    self.dirty = true;
                }
            }
            self.dry_steps -= 1;
            if self.dry_steps <= 0 || !any_left {
                self.flags &= !(8 | 32);
                self.flags |= 64;
                self.alpha_buf.fill(0);
                self.flakes.clear();
                self.dirty = true;
                self.last_env_capture = None;
            }
        }

        play_wiper_sound
    }

    /// Returns `true` when `glass_env.txr` needs a fresh GPU refraction capture: immediately on
    /// first wet frame, after `reset()`/drying, when `env_tex` changes, or every `>= 2` sim ticks
    /// (`30 Hz` on the 60 Hz sim clock) to avoid splitting 120 FPS MSAA passes on every frame.
    #[must_use]
    pub fn should_capture_glass_env(&self, env_tex: TextureId) -> bool {
        if !self.show_glass() {
            return false;
        }
        self.last_env_capture
            .is_none_or(|(tid, fc)| tid != env_tex || self.frame_counter.wrapping_sub(fc) >= 2)
    }

    /// Uploads dirty `txr\glass.txr` (`256×256` alpha mask) and seeds `txr\glass_env.txr`
    /// (`128×128`) mid-frame ONLY on the first rainy frame (or target recreation). Steady-state
    /// 30 Hz refraction refreshes run post-scene via [`Self::capture_env_post_scene`].
    pub fn upload_textures(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        cab_cluster: ClusterId,
    ) -> Result<(), RenderError> {
        self.upload_textures_guarded(engine, assets, cab_cluster, true)
    }

    /// Like [`Self::upload_textures`], but allows gating the initial mid-frame `glass_env.txr`
    /// capture to forward-facing camera angles (Deviation DEV-046) so looking rearward inside a
    /// 360° cabin when rain begins never seeds refraction with the dark rear cab wall.
    pub fn upload_textures_guarded(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        cab_cluster: ClusterId,
        allow_env_capture: bool,
    ) -> Result<(), RenderError> {
        if self.dirty
            && let Some(glass_idx) = assets.find_texture_index(cab_cluster, "glass.txr")
        {
            self.rebuild_rgba_from_alpha();
            assets.update_dynamic_rgba8_texture(
                engine,
                cab_cluster,
                glass_idx,
                Self::SURF_SIZE as u32,
                Self::SURF_SIZE as u32,
                &self.rgba_buf,
            )?;
            self.dirty = false;
        }

        if !self.show_glass() {
            self.last_env_capture = None;
            return Ok(());
        }
        if let Some(env_idx) = assets.find_texture_index(cab_cluster, "glass_env.txr") {
            let env_tex = assets.ensure_dynamic_rgba8_target(
                engine,
                cab_cluster,
                env_idx,
                Self::ENV_SIZE as u32,
                Self::ENV_SIZE as u32,
            )?;
            // Seed `glass_env.txr` mid-frame ONLY on the first rainy frame (or target recreation);
            // steady-state 30 Hz refreshes run post-scene via `capture_env_post_scene` so the
            // 4x MSAA `SceneHDR` pass stays unbroken and discards MSAA tile memory cleanly.
            let needs_initial_seed = match self.last_env_capture {
                Some((prev_tex, _)) => prev_tex != env_tex,
                None => true,
            };
            if allow_env_capture && needs_initial_seed && engine.capture_glass_refraction(env_tex) {
                self.last_env_capture = Some((env_tex, self.frame_counter));
            }
        }
        Ok(())
    }

    /// Refreshes `txr\glass_env.txr` (`128×128`) at 30 Hz cadence AFTER the main `SceneHDR` pass
    /// finishes, sampling the caller-supplied clean windshield `uv_rect` (above the dashboard and
    /// below any active top rear-view mirror) so raindrop refraction stays live without splitting
    /// the MSAA TBDR render pass.
    pub fn capture_env_post_scene(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        cab_cluster: ClusterId,
        uv_rect: [f32; 4],
    ) -> Result<(), RenderError> {
        if !self.show_glass() {
            return Ok(());
        }
        if let Some(env_idx) = assets.find_texture_index(cab_cluster, "glass_env.txr") {
            let env_tex = assets.ensure_dynamic_rgba8_target(
                engine,
                cab_cluster,
                env_idx,
                Self::ENV_SIZE as u32,
                Self::ENV_SIZE as u32,
            )?;
            if self.should_capture_glass_env(env_tex)
                && engine.capture_glass_refraction_rect(env_tex, uv_rect)
            {
                self.last_env_capture = Some((env_tex, self.frame_counter));
            }
        }
        Ok(())
    }
}
