//! Phase 7.3 expanded offscreen `wgpu` golden regression test suite verifying the explicit
//! color-space and `scene_ldr` readback parity policy across all major Phase 3–7 rendering paths:
//! 1. Daytime CSM opaque + cutout shadows
//! 2. Nighttime clustered headlights + offscreen streetlamp illumination + spotlight shadow atlas
//! 3. Rain puddles + dynamic `EnvProbe` + Desktop Prepass + SSR + fused `PostSsr1x` composite
//! 4. Bridge / overhead caster water shadows (`IS_WATER` + CSM)
//! 5. `ForwardHemi` 3D cabin interior + rear-view mirror + post-resolve 2D HUD parity (`<= 2` LSB)
//! 6. Mod sidecar PBR maps (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`)
//!    and stacked `materials.ini` merging (Modern vs `Classic` bypass)
//!
//! Zero retail game asset dependency — runs identically on Metal, Vulkan, DX12, and Lavapipe.

use std::sync::{Arc, Mutex, MutexGuard};

use openkor_formats::png::encode_rgb_png;
use openkor_formats::scene_res::{
    MaterialEntry, MaterialSpec, SceneResFile, SceneResMode, TextureFileEntry,
};
use openkor_math::Vec3;
use openkor_render::{
    BlendFactor, ClearFlags, ClusteredViewDesc, CsmShadowUniforms, CullMode, Draw2DBatchDesc,
    Draw3DState, FilterMode, ForwardHemiViewDesc, LightDesc, LightType, LogicalViewport,
    PBR_MAP_EMISSIVE, PBR_MAP_METALLIC, PBR_MAP_NORMAL, PBR_MAP_ROUGHNESS, PixelViewport,
    Quad2DSource, ReadbackFormat, ReadbackSource, ReflectionQuality, RenderConfig, RenderEngine,
    Rgba8MipLevel, SceneAssetBank, ScissorRect, SemanticMaterial, ShadowDrawDesc, ShadowQuality,
    SpotShadowSlotUniform, SpotShadowUniforms, StageState, SurfaceClass, SurfaceFlags,
    TextureColorSpace, TextureId, Vertex2D, Vertex3D, build_spot_shadow_matrix,
    compute_spot_atlas_layout,
};
use openkor_scene::ClusterId;
use openkor_vfs::{MemoryVfs, OverlayVfs, Vfs};

// Serialize offscreen GPU tests in-process (Lavapipe LLVM JIT safety).
static GOLDEN_LOCK: Mutex<()> = Mutex::new(());

struct LockedEngine {
    engine: RenderEngine,
    _guard: MutexGuard<'static, ()>,
}

impl core::ops::Deref for LockedEngine {
    type Target = RenderEngine;
    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl core::ops::DerefMut for LockedEngine {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.engine
    }
}

fn new_engine(w: u32, h: u32, msaa: u32) -> LockedEngine {
    let guard = GOLDEN_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let engine = RenderEngine::new_offscreen(RenderConfig {
        width: w,
        height: h,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: msaa,
        render_scale: 1.0,
        auto_render_scale: false,
    })
    .expect("offscreen wgpu RenderEngine must initialize");
    LockedEngine {
        engine,
        _guard: guard,
    }
}

fn read_scene_rgba(engine: &mut RenderEngine) -> Vec<u8> {
    let (w, h) = engine.scene_size();
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    engine
        .readback(
            ReadbackSource::Scene,
            None,
            &mut out,
            w,
            h,
            (w * 4) as usize,
            ReadbackFormat::Rgba8,
        )
        .expect("scene_ldr RGBA8 readback must succeed");
    out
}

fn region_mean_rgb(buf: &[u8], w: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let mut cnt = 0.0f64;
    for y in y0..y1 {
        for x in x0..x1 {
            let off = ((y * w + x) * 4) as usize;
            sum[0] += f64::from(buf[off]);
            sum[1] += f64::from(buf[off + 1]);
            sum[2] += f64::from(buf[off + 2]);
            cnt += 1.0;
        }
    }
    let inv = if cnt > 0.0 { 1.0 / cnt } else { 0.0 };
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

fn luma(rgb: [f32; 3]) -> f32 {
    0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
}

/// Column-major D3D7 `[0, 1]` perspective projection matrix (`+Z` forward in view space).
fn perspective_d3d7(aspect: f32, fov_y_rad: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let q = far / (far - near);
    [
        f / aspect,
        0.0,
        0.0,
        0.0, //
        0.0,
        f,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -near * q,
        0.0, //
    ]
}

/// D3D7 Z-up look-at view matrix (`+Z` forward in camera space, `+X` right, `+Y` up).
fn look_at_z_up(eye: [f32; 3], target: [f32; 3]) -> [f32; 16] {
    let f = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
    let fl = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-6);
    let fwd = [f[0] / fl, f[1] / fl, f[2] / fl];
    let r = [fwd[1], -fwd[0], 0.0];
    let rl = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().max(1e-6);
    let right = [r[0] / rl, r[1] / rl, r[2] / rl];
    let up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ];
    let tx = -(right[0] * eye[0] + right[1] * eye[1] + right[2] * eye[2]);
    let ty = -(up[0] * eye[0] + up[1] * eye[1] + up[2] * eye[2]);
    let tz = -(fwd[0] * eye[0] + fwd[1] * eye[1] + fwd[2] * eye[2]);
    [
        right[0], up[0], fwd[0], 0.0, //
        right[1], up[1], fwd[1], 0.0, //
        right[2], up[2], fwd[2], 0.0, //
        tx, ty, tz, 1.0, //
    ]
}

/// Top-down orthographic light view-projection mapping `[-half, half]` in X/Y and `[z_top, z_bot]`
/// to D3D7/WebGPU `[0, 1]` NDC depth (light shines straight down `-Z`).
fn top_down_ortho_vp(cx: f32, cy: f32, half: f32, z_top: f32, z_bot: f32) -> [f32; 16] {
    let s = 1.0 / half;
    let dz = (z_top - z_bot).max(1e-3);
    [
        s,
        0.0,
        0.0,
        0.0, //
        0.0,
        s,
        0.0,
        0.0, //
        0.0,
        0.0,
        -1.0 / dz,
        0.0, //
        -cx * s,
        -cy * s,
        z_top / dz,
        1.0, //
    ]
}

fn make_horizontal_quad(
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z: f32,
    rgba: [f32; 4],
) -> [Vertex3D; 6] {
    let v = |x: f32, y: f32, u: f32, tv: f32| {
        Vertex3D::from_f32_color([x, y, z], [0.0, 0.0, 1.0], rgba, [u, tv], [u, tv])
    };
    let a = v(x0, y0, 0.0, 0.0);
    let b = v(x1, y0, 1.0, 0.0);
    let c = v(x1, y1, 1.0, 1.0);
    let d = v(x0, y1, 0.0, 1.0);
    [a, b, c, a, c, d]
}

fn make_vertical_quad_y(
    x0: f32,
    x1: f32,
    y: f32,
    z0: f32,
    z1: f32,
    rgba: [f32; 4],
) -> [Vertex3D; 6] {
    let v = |x: f32, z: f32, u: f32, tv: f32| {
        Vertex3D::from_f32_color([x, y, z], [0.0, -1.0, 0.0], rgba, [u, tv], [u, tv])
    };
    let a = v(x0, z0, 0.0, 1.0);
    let b = v(x1, z0, 1.0, 1.0);
    let c = v(x1, z1, 1.0, 0.0);
    let d = v(x0, z1, 0.0, 0.0);
    [a, b, c, a, c, d]
}

fn base_lit_state(
    w: u32,
    h: u32,
    view: [f32; 16],
    proj: [f32; 16],
    sem: SemanticMaterial,
) -> Draw3DState {
    let mut st = Draw3DState {
        has_normal: true,
        has_diffuse: true,
        lighting_enable: true,
        color_vertex: true,
        diff_mat_src: 1,
        amb_mat_src: 1,
        cull_mode: CullMode::None,
        pixel_viewport: PixelViewport::full(w, h),
        logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
        view_matrix: view,
        proj_matrix: proj,
        semantic_material: sem,
        ..Draw3DState::default()
    };
    st.stages[0].color_op = 1; // untextured by default
    st
}

#[test]
fn golden_1_daytime_csm_opaque_and_cutout_shadows_determinism() {
    let (w, h) = (160u32, 120u32);
    let mut engine = new_engine(w, h, 1);
    engine.set_shadow_quality(ShadowQuality::High);

    // 4x4 cutout texture: left half alpha=255 (casts shadow), right half alpha=0 (lets sunlight through).
    let mut cutout_rgba = Vec::with_capacity(4 * 4 * 4);
    for _y in 0..4 {
        for x in 0..4 {
            let a = if x < 2 { 255u8 } else { 0u8 };
            cutout_rgba.extend_from_slice(&[200, 220, 180, a]);
        }
    }
    let cutout_tex = engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[Rgba8MipLevel {
                width: 4,
                height: 4,
                data: &cutout_rgba,
            }],
            true,
            false,
            TextureColorSpace::Srgb,
        )
        .unwrap();

    let view = look_at_z_up([0.0, -14.0, 9.0], [0.0, 0.0, 0.0]);
    let proj = perspective_d3d7(w as f32 / h as f32, 60.0_f32.to_radians(), 0.5, 120.0);
    let sun = LightDesc {
        kind: LightType::Directional,
        direction: [0.0, 0.0, -1.0],
        diffuse: [1.0, 0.98, 0.92, 1.0],
        ambient: [0.15, 0.16, 0.18, 1.0],
        ..LightDesc::default()
    };
    let csm_vp = top_down_ortho_vp(0.0, 0.0, 12.0, 20.0, -4.0);
    let mut csm = CsmShadowUniforms {
        shadow_cam_pos: [0.0, -14.0, 9.0, 80.0],
        shadow_params: [0.85, 120.0, 1.0, 0.5],
        shadow_meta: [1, 0, 1, 0],
        sun_dir: [0.0, 0.0, -1.0, 0.0],
        ..CsmShadowUniforms::default()
    };
    csm.light_view_proj[0] = csm_vp;
    csm.cascade_texel_size[0] = 24.0 / 2048.0;

    let ground = make_horizontal_quad(-10.0, 10.0, -10.0, 10.0, 0.0, [0.85, 0.85, 0.85, 1.0]);
    let opaque_caster = make_horizontal_quad(-6.0, -2.0, -5.0, 5.0, 4.0, [0.4, 0.4, 0.4, 1.0]);
    let cutout_caster = make_horizontal_quad(1.0, 5.0, -5.0, 5.0, 4.0, [0.4, 0.7, 0.4, 1.0]);

    let render_once = |eng: &mut RenderEngine| -> Vec<u8> {
        eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.4, 0.6, 0.9, 1.0], 1.0, None);
        eng.set_csm_shadow_uniforms(&csm);
        eng.begin_shadow_cascade(0, &csm_vp);
        eng.draw_shadow_3d(&ShadowDrawDesc::default(), &opaque_caster, None);
        eng.draw_shadow_3d(
            &ShadowDrawDesc {
                cutout_texture: Some(cutout_tex),
                ..ShadowDrawDesc::default()
            },
            &cutout_caster,
            None,
        );
        eng.end_shadow_cascade();

        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view,
            proj_matrix: proj,
            pixel_viewport: PixelViewport::full(w, h),
            near_z: 0.5,
            far_z: 120.0,
            sky_ambient: [0.22, 0.25, 0.30, 1.0],
            ground_ambient: [0.12, 0.12, 0.12, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[sun],
            local_lights: &[],
        });
        let sem_ground = SemanticMaterial::from_class(
            SurfaceClass::Default,
            SurfaceFlags::RECEIVES_SHADOW | SurfaceFlags::CASTS_SHADOW,
        );
        let st = base_lit_state(w, h, view, proj, sem_ground);
        eng.draw_3d(&st, &ground, None).unwrap();
        eng.end_clustered_view();
        eng.resolve_hdr_to_ldr();
        read_scene_rgba(eng)
    };

    let frame1 = render_once(&mut engine);
    let frame2 = render_once(&mut engine);
    assert_eq!(
        frame1, frame2,
        "Daytime CSM golden must be 0-LSB deterministic"
    );

    let sunlit = luma(region_mean_rgb(&frame1, w, 74, 54, 86, 68));
    let opaque_umbra = luma(region_mean_rgb(&frame1, w, 40, 54, 56, 68));
    let cutout_shadow = luma(region_mean_rgb(&frame1, w, 90, 54, 100, 68));
    let cutout_clear = luma(region_mean_rgb(&frame1, w, 106, 54, 118, 68));

    assert!(
        opaque_umbra < sunlit * 0.72,
        "Opaque CSM shadow must darken ground visibly: umbra={opaque_umbra:.1}, sunlit={sunlit:.1}"
    );
    assert!(
        cutout_shadow < cutout_clear * 0.80,
        "Cutout CSM caster must cast shadow only on opaque half: shadow={cutout_shadow:.1}, clear={cutout_clear:.1}"
    );
}

#[test]
fn golden_2_nighttime_clustered_headlights_offscreen_streetlamp_and_spot_shadow() {
    let (w, h) = (160u32, 120u32);
    let mut engine = new_engine(w, h, 1);
    engine.set_shadow_quality(ShadowQuality::High);

    let view = look_at_z_up([0.0, 0.0, 4.0], [0.0, 16.0, 0.0]);
    let proj = perspective_d3d7(w as f32 / h as f32, 60.0_f32.to_radians(), 0.5, 100.0);

    // Spotlight #0 (headlight) at (0, 2, 1.5) shining +Y with shadow slot 0.
    let spot_pos = [0.0f32, 2.0, 1.5];
    let spot_dir = [0.0f32, 0.99, -0.14];
    let spot_phi = 55.0_f32.to_radians();
    let (spot_vp, _) = build_spot_shadow_matrix(
        Vec3::new(spot_pos[0], spot_pos[1], spot_pos[2]),
        Vec3::new(spot_dir[0], spot_dir[1], spot_dir[2]),
        0.35,
        32.0,
        spot_phi,
    );
    let layout = compute_spot_atlas_layout(
        ShadowQuality::High,
        engine.adapter_info().max_texture_dimension_2d,
    );
    let vp_tile = layout.tile_viewport(0);
    let mut spot_u = SpotShadowUniforms {
        slots: [SpotShadowSlotUniform::default(); 16],
        meta: [1, 0, 1, layout.grid_cols | (layout.grid_rows << 8)],
    };
    let inv_tile = 1.0 / (vp_tile[2].max(1) as f32);
    spot_u.slots[0] = SpotShadowSlotUniform {
        light_view_proj: spot_vp,
        uv_rect: layout.tile_uv_rect(0),
        bias_params: [inv_tile, 0.0008, 1.0, inv_tile],
    };

    let headlight = LightDesc {
        kind: LightType::Spot,
        position: spot_pos,
        direction: spot_dir,
        diffuse: [1.8, 1.75, 1.6, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.02, 0.002],
        range: 32.0,
        falloff: 1.0,
        theta: 24.0_f32.to_radians(),
        phi: spot_phi,
        grazing_lift: 0.25,
        shadow_slot: 0,
        shadow_strength: 0.95,
    };
    // Offscreen warm streetlamp positioned OUTSIDE left edge of camera frustum (x = -12, y = 12, z = 4)
    // whose 18 m radius illuminates the left visible road lane.
    let offscreen_lamp = LightDesc {
        kind: LightType::Point,
        position: [-12.0, 12.0, 4.0],
        direction: [0.0, 0.0, -1.0],
        diffuse: [2.2, 1.3, 0.35, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.04, 0.004],
        range: 18.0,
        ..LightDesc::default()
    };

    let road = make_horizontal_quad(-14.0, 14.0, 1.0, 34.0, 0.0, [0.7, 0.7, 0.7, 1.0]);
    let blocker = make_vertical_quad_y(0.5, 3.5, 9.0, 0.0, 3.5, [0.25, 0.25, 0.25, 1.0]);

    let render_once = |eng: &mut RenderEngine| -> Vec<u8> {
        eng.clear(
            ClearFlags::COLOR_AND_DEPTH,
            [0.01, 0.01, 0.02, 1.0],
            1.0,
            None,
        );
        eng.set_spot_shadow_uniforms(&spot_u);
        eng.begin_spot_shadow_tile(0, vp_tile, &spot_vp);
        eng.draw_shadow_3d(&ShadowDrawDesc::default(), &blocker, None);
        eng.end_spot_shadow_tile();

        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view,
            proj_matrix: proj,
            pixel_viewport: PixelViewport::full(w, h),
            near_z: 0.5,
            far_z: 100.0,
            sky_ambient: [0.01, 0.01, 0.02, 1.0],
            ground_ambient: [0.005, 0.005, 0.01, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[],
            local_lights: &[headlight, offscreen_lamp],
        });
        let sem = SemanticMaterial::from_class(
            SurfaceClass::Asphalt,
            SurfaceFlags::RECEIVES_SHADOW | SurfaceFlags::CASTS_SHADOW,
        );
        let st = base_lit_state(w, h, view, proj, sem);
        eng.draw_3d(&st, &road, None).unwrap();
        eng.draw_3d(&st, &blocker, None).unwrap();
        eng.end_clustered_view();
        eng.resolve_hdr_to_ldr();
        read_scene_rgba(eng)
    };

    let f1 = render_once(&mut engine);
    let f2 = render_once(&mut engine);
    assert_eq!(f1, f2, "Night clustered golden must be 0-LSB deterministic");

    let beam_lit = region_mean_rgb(&f1, w, 58, 72, 74, 88);
    let behind_blocker = region_mean_rgb(&f1, w, 92, 62, 108, 74);
    let offscreen_pool = region_mean_rgb(&f1, w, 8, 70, 26, 90);

    assert!(
        luma(beam_lit) > 35.0 && luma(beam_lit) > luma(behind_blocker) * 1.45,
        "Headlight cone must illuminate road and cast spot shadow behind blocker: lit={beam_lit:?}, shadow={behind_blocker:?}"
    );
    assert!(
        offscreen_pool[0] > 30.0 && offscreen_pool[0] > offscreen_pool[2] * 1.4,
        "Offscreen warm streetlamp must illuminate visible left lane: rgb={offscreen_pool:?}"
    );
}

#[test]
fn golden_3_rain_puddles_envprobe_prepass_ssr_and_fused_composite() {
    let (w, h) = (160u32, 120u32);
    let mut engine = new_engine(w, h, 1);
    engine.set_reflection_quality(ReflectionQuality::High);

    let view = look_at_z_up([0.0, 0.0, 2.5], [0.0, 14.0, 0.0]);
    let proj = perspective_d3d7(w as f32 / h as f32, 60.0_f32.to_radians(), 0.5, 100.0);
    let sun = LightDesc {
        kind: LightType::Directional,
        direction: [0.0, 0.4, -0.9],
        diffuse: [0.45, 0.48, 0.55, 1.0],
        ambient: [0.15, 0.17, 0.22, 1.0],
        ..LightDesc::default()
    };

    let road = make_horizontal_quad(-12.0, 12.0, 1.0, 40.0, 0.0, [0.22, 0.22, 0.24, 1.0]);
    let sign = make_vertical_quad_y(-4.0, 4.0, 16.0, 0.0, 6.0, [0.3, 0.95, 1.0, 1.0]);
    let sem_road = SemanticMaterial::from_class(
        SurfaceClass::Asphalt,
        SurfaceFlags::WET_SURFACE | SurfaceFlags::RECEIVES_SHADOW,
    );
    let sem_sign = SemanticMaterial::from_class(SurfaceClass::Emissive, SurfaceFlags::EMISSIVE);

    let render_scene = |eng: &mut RenderEngine, wetness: f32| -> (Vec<u8>, u32) {
        eng.set_surface_wetness(wetness, wetness, 1.25);
        for face in 0..6u8 {
            eng.begin_env_probe_face(face, [0.25, 0.55, 0.95, 1.0]);
            eng.end_env_probe_face();
        }

        eng.clear(
            ClearFlags::COLOR_AND_DEPTH,
            [0.10, 0.22, 0.42, 1.0],
            1.0,
            None,
        );
        let st_road = base_lit_state(w, h, view, proj, sem_road);
        let mut st_sign = base_lit_state(w, h, view, proj, sem_sign);
        st_sign.lighting_enable = false;

        let did_prepass = eng.begin_prepass();
        if did_prepass {
            eng.set_primary_camera_matrices(&view, &proj);
            eng.draw_3d(&st_road, &road, None).unwrap();
            eng.draw_3d(&st_sign, &sign, None).unwrap();
            eng.end_prepass();
        }

        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view,
            proj_matrix: proj,
            pixel_viewport: PixelViewport::full(w, h),
            near_z: 0.5,
            far_z: 100.0,
            sky_ambient: [0.18, 0.22, 0.30, 1.0],
            ground_ambient: [0.06, 0.06, 0.07, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[sun],
            local_lights: &[],
        });
        eng.draw_3d(&st_road, &road, None).unwrap();
        eng.draw_3d(&st_sign, &sign, None).unwrap();
        eng.end_clustered_view();

        if did_prepass && eng.desktop_ssr_active() {
            eng.execute_ssr_pass();
            eng.begin_post_ssr_scene_pass();
            let mut st_post = st_sign.clone();
            st_post.alpha_blend_enable = true;
            st_post.src_blend = BlendFactor::SrcAlpha;
            st_post.dst_blend = BlendFactor::InvSrcAlpha;
            st_post.z_write_enable = false;
            let rain_streak = make_vertical_quad_y(-0.2, 0.2, 8.0, 1.0, 2.0, [0.7, 0.8, 0.9, 0.15]);
            eng.draw_3d(&st_post, &rain_streak, None).unwrap();
            eng.end_post_ssr_scene_pass();
        }
        eng.resolve_hdr_to_ldr();
        let buf = read_scene_rgba(eng);
        let fused = eng.last_flush_stats().fused_composite_passes;
        (buf, fused)
    };

    let (dry, _) = render_scene(&mut engine, 0.0);
    let (wet1, fused1) = render_scene(&mut engine, 1.0);
    let (wet2, _) = render_scene(&mut engine, 1.0);

    assert_eq!(
        wet1, wet2,
        "Rain puddle + SSR golden must be 0-LSB deterministic"
    );
    if engine.desktop_ssr_active() {
        assert!(
            fused1 > 0,
            "Desktop SSR + PostSsr1x must fuse SSR composite pass (fused={fused1})"
        );
    }

    let dry_road = region_mean_rgb(&dry, w, 40, 82, 120, 114);
    let wet_road = region_mean_rgb(&wet1, w, 40, 82, 120, 114);
    let color_shift = (wet_road[0] - dry_road[0]).abs()
        + (wet_road[1] - dry_road[1]).abs()
        + (wet_road[2] - dry_road[2]).abs();
    assert!(
        color_shift > 12.0 && wet_road[2] > dry_road[2] + 5.0,
        "Wet road puddles + SSR/EnvProbe must visibly reflect sky/sign into road: dry={dry_road:?}, wet={wet_road:?}"
    );
}

#[test]
fn golden_4_bridge_overhead_caster_water_shadows() {
    let (w, h) = (160u32, 120u32);
    let mut engine = new_engine(w, h, 1);
    engine.set_shadow_quality(ShadowQuality::High);

    let view = look_at_z_up([0.0, -14.0, 10.0], [0.0, 0.0, 0.0]);
    let proj = perspective_d3d7(w as f32 / h as f32, 60.0_f32.to_radians(), 0.5, 120.0);
    let csm_vp = top_down_ortho_vp(0.0, 0.0, 12.0, 20.0, -4.0);
    let mut csm = CsmShadowUniforms {
        shadow_cam_pos: [0.0, -14.0, 10.0, 80.0],
        shadow_params: [0.90, 120.0, 1.0, 0.5],
        shadow_meta: [1, 0, 1, 0],
        sun_dir: [0.0, 0.0, -1.0, 0.0],
        ..CsmShadowUniforms::default()
    };
    csm.light_view_proj[0] = csm_vp;
    csm.cascade_texel_size[0] = 24.0 / 2048.0;

    let water = make_horizontal_quad(-10.0, 10.0, -10.0, 10.0, 0.0, [0.18, 0.46, 0.72, 1.0]);
    let bridge = make_horizontal_quad(-2.5, 2.5, -10.0, 10.0, 4.5, [0.35, 0.35, 0.35, 1.0]);

    let render_once = |eng: &mut RenderEngine| -> Vec<u8> {
        eng.clear(
            ClearFlags::COLOR_AND_DEPTH,
            [0.4, 0.6, 0.85, 1.0],
            1.0,
            None,
        );
        eng.set_csm_shadow_uniforms(&csm);
        eng.begin_shadow_cascade(0, &csm_vp);
        eng.draw_shadow_3d(&ShadowDrawDesc::default(), &bridge, None);
        eng.end_shadow_cascade();

        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view,
            proj_matrix: proj,
            pixel_viewport: PixelViewport::full(w, h),
            near_z: 0.5,
            far_z: 120.0,
            sky_ambient: [0.25, 0.30, 0.35, 1.0],
            ground_ambient: [0.12, 0.12, 0.14, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[],
            local_lights: &[],
        });
        let sem_water = SemanticMaterial::from_class(
            SurfaceClass::Water,
            SurfaceFlags::IS_WATER | SurfaceFlags::RECEIVES_SHADOW,
        );
        let mut st_water = base_lit_state(w, h, view, proj, sem_water);
        st_water.lighting_enable = false;
        eng.draw_3d(&st_water, &water, None).unwrap();
        eng.end_clustered_view();
        eng.resolve_hdr_to_ldr();
        read_scene_rgba(eng)
    };

    let f1 = render_once(&mut engine);
    let f2 = render_once(&mut engine);
    assert_eq!(
        f1, f2,
        "Bridge water shadow golden must be 0-LSB deterministic"
    );

    let water_under_bridge = luma(region_mean_rgb(&f1, w, 72, 66, 88, 86));
    let water_sunlit = luma(region_mean_rgb(&f1, w, 24, 66, 40, 86));
    assert!(
        water_under_bridge < water_sunlit * 0.80,
        "Bridge CSM shadow must visibly darken water beneath deck: under={water_under_bridge:.1}, sunlit={water_sunlit:.1}"
    );
}

#[test]
fn golden_5_cabin_forward_hemi_mirror_and_scene_ldr_hud_parity() {
    let (w, h) = (160u32, 120u32);
    let mut engine = new_engine(w, h, 1);

    let view = look_at_z_up([0.0, 0.0, 2.0], [0.0, 10.0, 2.0]);
    let proj = perspective_d3d7(w as f32 / h as f32, 60.0_f32.to_radians(), 0.2, 80.0);
    let mut mirror_proj = proj;
    mirror_proj[0] = -mirror_proj[0];
    let mirror_view = look_at_z_up([0.0, 0.0, 2.0], [0.0, -10.0, 2.0]);

    let world_sun = LightDesc {
        kind: LightType::Directional,
        direction: [0.0, 0.6, -0.8],
        diffuse: [0.9, 0.9, 0.9, 1.0],
        ..LightDesc::default()
    };
    let cab_light = LightDesc {
        kind: LightType::Directional,
        direction: [0.0, 1.0, -0.3],
        diffuse: [0.85, 0.72, 0.55, 1.0],
        ..LightDesc::default()
    };

    let front_wall = make_vertical_quad_y(-8.0, 8.0, 12.0, -2.0, 6.0, [0.15, 0.75, 0.25, 1.0]);
    let rear_wall = make_vertical_quad_y(-8.0, 8.0, -12.0, -2.0, 6.0, [0.85, 0.18, 0.18, 1.0]);
    let cab_dash = make_vertical_quad_y(-2.0, 2.0, 1.5, 0.5, 1.75, [0.55, 0.45, 0.35, 1.0]);

    let hud_srgb = [64u8, 180u8, 224u8, 255u8];
    let hud_col = [
        f32::from(hud_srgb[0]) / 255.0,
        f32::from(hud_srgb[1]) / 255.0,
        f32::from(hud_srgb[2]) / 255.0,
        1.0,
    ];
    let hud_quad = [
        Vertex2D::from_f32_color([0.0, 0.0], [0.0, 0.0], hud_col, [0.0, 0.0, 1.0, 1.0]),
        Vertex2D::from_f32_color([160.0, 0.0], [1.0, 0.0], hud_col, [0.0, 0.0, 1.0, 1.0]),
        Vertex2D::from_f32_color([160.0, 14.0], [1.0, 1.0], hud_col, [0.0, 0.0, 1.0, 1.0]),
        Vertex2D::from_f32_color([0.0, 0.0], [0.0, 0.0], hud_col, [0.0, 0.0, 1.0, 1.0]),
        Vertex2D::from_f32_color([160.0, 14.0], [1.0, 1.0], hud_col, [0.0, 0.0, 1.0, 1.0]),
        Vertex2D::from_f32_color([0.0, 14.0], [0.0, 1.0], hud_col, [0.0, 0.0, 1.0, 1.0]),
    ];

    let render_once = |eng: &mut RenderEngine| -> Vec<u8> {
        eng.clear(
            ClearFlags::COLOR_AND_DEPTH,
            [0.05, 0.05, 0.08, 1.0],
            1.0,
            None,
        );
        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view,
            proj_matrix: proj,
            pixel_viewport: PixelViewport::full(w, h),
            near_z: 0.2,
            far_z: 80.0,
            sky_ambient: [0.25, 0.25, 0.25, 1.0],
            ground_ambient: [0.15, 0.15, 0.15, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[world_sun],
            local_lights: &[],
        });
        let st_world = base_lit_state(w, h, view, proj, SemanticMaterial::default());
        eng.draw_3d(&st_world, &front_wall, None).unwrap();
        eng.end_clustered_view();

        let mirror_vp = PixelViewport {
            x: 48,
            y: 18,
            width: 64,
            height: 30,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        eng.clear(
            ClearFlags::COLOR_AND_DEPTH,
            [0.02, 0.02, 0.02, 1.0],
            1.0,
            Some(ScissorRect {
                x: 48,
                y: 18,
                width: 64,
                height: 30,
            }),
        );
        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: mirror_view,
            proj_matrix: mirror_proj,
            pixel_viewport: mirror_vp,
            near_z: 0.2,
            far_z: 80.0,
            sky_ambient: [0.35, 0.35, 0.35, 1.0],
            ground_ambient: [0.20, 0.20, 0.20, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[world_sun],
            local_lights: &[],
        });
        let mut st_mirror =
            base_lit_state(w, h, mirror_view, mirror_proj, SemanticMaterial::default());
        st_mirror.pixel_viewport = mirror_vp;
        st_mirror.lighting_enable = false;
        eng.draw_3d(&st_mirror, &rear_wall, None).unwrap();
        eng.end_clustered_view();

        eng.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None);
        eng.begin_forward_hemi_view(&ForwardHemiViewDesc {
            sky_ambient: [0.30, 0.28, 0.25, 1.0],
            ground_ambient: [0.12, 0.10, 0.08, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[cab_light],
            local_lights: &[],
        });
        let sem_cab = SemanticMaterial::from_class(SurfaceClass::CabInterior, SurfaceFlags::NONE);
        let st_cab = base_lit_state(w, h, view, proj, sem_cab);
        eng.draw_3d(&st_cab, &cab_dash, None).unwrap();
        eng.end_forward_hemi_view();

        eng.resolve_hdr_to_ldr();
        eng.draw_2d_quads(
            &Draw2DBatchDesc {
                source: Quad2DSource::Solid,
                filter: FilterMode::Nearest,
                color_key: false,
                sharp_2d: false,
                output_box: ScissorRect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                },
                logical_width: w,
                logical_height: h,
            },
            &hud_quad,
        );
        read_scene_rgba(eng)
    };

    let f1 = render_once(&mut engine);
    let f2 = render_once(&mut engine);
    assert_eq!(
        f1, f2,
        "Cabin + mirror + HUD golden must be 0-LSB deterministic"
    );

    let hud_px = region_mean_rgb(&f1, w, 10, 3, 150, 11);
    for ch in 0..3 {
        let diff = (hud_px[ch] - f32::from(hud_srgb[ch])).abs();
        assert!(
            diff <= 2.0,
            "Post-resolve scene_ldr HUD channel {ch} exceeded 2 LSB parity: got {:.2}, expected {}",
            hud_px[ch],
            hud_srgb[ch]
        );
    }
    let mirror_rgb = region_mean_rgb(&f1, w, 60, 24, 100, 42);
    assert!(
        mirror_rgb[0] > 140.0 && mirror_rgb[0] > mirror_rgb[1] * 2.5,
        "Rear-view mirror must show rear red wall: {mirror_rgb:?}"
    );
    let ext_rgb = region_mean_rgb(&f1, w, 12, 30, 36, 56);
    assert!(
        ext_rgb[1] > ext_rgb[0] * 1.8 && ext_rgb[1] > 40.0,
        "Main world view must show green exterior wall: {ext_rgb:?}"
    );
    let cab_rgb = region_mean_rgb(&f1, w, 55, 86, 105, 112);
    assert!(
        luma(cab_rgb) > 40.0 && cab_rgb[0] > cab_rgb[2],
        "ForwardHemi cabin dashboard must render lit over exterior world: {cab_rgb:?}"
    );
}

#[test]
fn golden_6_pbr_mod_sidecars_and_stacked_materials_modern_vs_classic() {
    let (w, h) = (160u32, 120u32);
    let mut engine = new_engine(w, h, 1);
    engine.set_reflection_quality(ReflectionQuality::Medium);

    for face in 0..6u8 {
        engine.begin_env_probe_face(face, [0.45, 0.55, 0.75, 1.0]);
        engine.end_env_probe_face();
    }

    let base = Arc::new(MemoryVfs::new());
    base.write("materials.ini", b"[mod_panel]\nroughness = 0.85\n")
        .unwrap();
    let mod1 = Arc::new(MemoryVfs::new());
    mod1.write("MATERIALS.INI", b"[mod_panel]\nemissive_gain = 1.5\n")
        .unwrap();
    let mod2 = Arc::new(MemoryVfs::new());
    mod2.create_dir_all("ENV/txr").unwrap();
    let tilted_n = encode_rgb_png(4, 4, &[230, 128, 170, 255].repeat(16)).unwrap();
    let smooth_r = encode_rgb_png(4, 4, &[20, 20, 20, 255].repeat(16)).unwrap();
    let high_m = encode_rgb_png(2, 2, &[240, 240, 240, 255].repeat(4)).unwrap();
    let warm_em = encode_rgb_png(4, 4, &[255, 128, 0, 255].repeat(16)).unwrap();
    mod2.write("ENV/txr/panel_normal.png", &tilted_n).unwrap();
    mod2.write("ENV/txr/panel_roughness.png", &smooth_r)
        .unwrap();
    mod2.write("ENV/txr/panel_metallic.png", &high_m).unwrap();
    mod2.write("ENV/txr/panel_emissive.png", &warm_em).unwrap();

    let vfs = OverlayVfs::new(vec![mod2, mod1], base);

    let res = SceneResFile {
        mode: SceneResMode::Text,
        colors: Vec::new(),
        effects: Vec::new(),
        palette_files: Vec::new(),
        sound_files: Vec::new(),
        sounds: Vec::new(),
        back_files: Vec::new(),
        mask_files: Vec::new(),
        texture_files: vec![TextureFileEntry {
            name: r"txr\panel.txr".into(),
            noload: false,
            bumpcoord: false,
            memfix: false,
            extra_param: 0,
            payload: None,
        }],
        materials: vec![MaterialEntry {
            name: "mod_panel".into(),
            raw_spec: String::new(),
            spec: MaterialSpec {
                tex_idx: 0,
                ..MaterialSpec::default()
            },
        }],
    };

    let cid = ClusterId(0);
    let mut bank = SceneAssetBank::new();
    bank.register_cluster_res(cid, res, Vec::new(), "ENV", Some(&vfs), true);
    bank.load_material_overrides_from_vfs(&vfs, "materials.ini");
    let sem = bank.semantic_material(cid, 0);
    assert!((sem.roughness - 0.85).abs() < 1e-5);
    assert!((sem.emissive_gain - 1.5).abs() < 1e-5);

    let albedo_tex = engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[Rgba8MipLevel {
                width: 2,
                height: 2,
                data: &[140, 140, 140, 255].repeat(4),
            }],
            false,
            false,
            TextureColorSpace::Srgb,
        )
        .unwrap();
    let pbr_maps = bank.get_or_upload_pbr_sidecars(&mut engine, cid, 0, Some(&vfs));
    assert_eq!(
        pbr_maps.mask,
        PBR_MAP_NORMAL | PBR_MAP_ROUGHNESS | PBR_MAP_METALLIC | PBR_MAP_EMISSIVE
    );

    let view = look_at_z_up([0.0, -5.0, 2.0], [0.0, 0.0, 2.0]);
    let proj = perspective_d3d7(w as f32 / h as f32, 55.0_f32.to_radians(), 0.2, 60.0);
    let quad = make_vertical_quad_y(-2.5, 2.5, 0.0, 0.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
    let side_light = LightDesc {
        kind: LightType::Directional,
        direction: [-0.92, 0.39, 0.0],
        diffuse: [1.0, 1.0, 1.0, 1.0],
        ..LightDesc::default()
    };

    let render_variant =
        |eng: &mut RenderEngine, modern: bool, maps: openkor_render::PbrTextureMaps, dark: bool| {
            eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            let mut st = base_lit_state(w, h, view, proj, sem);
            st.stages[0] = StageState::default_stage(0);
            st.stages[0].texture = albedo_tex;
            st.pbr_maps = maps;

            if modern {
                let dir_lights = if dark { &[][..] } else { &[side_light][..] };
                eng.begin_clustered_view(&ClusteredViewDesc {
                    view_matrix: view,
                    proj_matrix: proj,
                    pixel_viewport: PixelViewport::full(w, h),
                    near_z: 0.2,
                    far_z: 60.0,
                    sky_ambient: if dark {
                        [0.0; 4]
                    } else {
                        [0.05, 0.05, 0.05, 1.0]
                    },
                    ground_ambient: [0.0; 4],
                    hemi_up: [0.0, 0.0, 1.0],
                    directional_lights: dir_lights,
                    local_lights: &[],
                });
                eng.draw_3d(&st, &quad, None).unwrap();
                eng.end_clustered_view();
            } else {
                st.light_count = usize::from(!dark);
                if !dark {
                    st.lights[0] = side_light;
                }
                st.global_ambient = [0.05, 0.05, 0.05, 1.0];
                eng.draw_3d(&st, &quad, None).unwrap();
            }
            eng.resolve_hdr_to_ldr();
            read_scene_rgba(eng)
        };

    let mut n_only = pbr_maps;
    n_only.mask = PBR_MAP_NORMAL;
    let modern_base = render_variant(&mut engine, true, Default::default(), false);
    let modern_norm = render_variant(&mut engine, true, n_only, false);
    assert!(
        luma(region_mean_rgb(&modern_norm, w, 50, 35, 110, 85))
            > luma(region_mean_rgb(&modern_base, w, 50, 35, 110, 85)) + 15.0,
        "Tilted sidecar normal map must shift grazing shading in Modern mode"
    );

    let mut rm_only = pbr_maps;
    rm_only.mask = PBR_MAP_ROUGHNESS | PBR_MAP_METALLIC;
    let modern_rm = render_variant(&mut engine, true, rm_only, false);
    assert!(
        luma(region_mean_rgb(&modern_rm, w, 50, 35, 110, 85))
            > luma(region_mean_rgb(&modern_base, w, 50, 35, 110, 85)) + 15.0,
        "Smooth metallic sidecar map must lift specular/IBL over matte default"
    );

    let mut em_only = pbr_maps;
    em_only.mask = PBR_MAP_EMISSIVE;
    let modern_em1 = render_variant(&mut engine, true, em_only, true);
    let modern_em2 = render_variant(&mut engine, true, em_only, true);
    assert_eq!(
        modern_em1, modern_em2,
        "PBR sidecar emissive render must be 0-LSB deterministic"
    );
    let em_rgb = region_mean_rgb(&modern_em1, w, 50, 35, 110, 85);
    assert!(
        em_rgb[0] > 200.0 && em_rgb[1] > 100.0 && em_rgb[2] < 20.0,
        "Emissive sidecar map must glow warm orange in pitch darkness: {em_rgb:?}"
    );

    let classic_unmapped = render_variant(&mut engine, false, Default::default(), false);
    let classic_with_pbr = render_variant(&mut engine, false, pbr_maps, false);
    assert_eq!(
        classic_unmapped, classic_with_pbr,
        "Classic mode must bypass sidecar PBR maps identically"
    );

    // E. Exercise Desktop Prepass + SSR with `HAS_PBR_MAPS = true` (`prepass.wgsl` normal/roughness
    //    branch) comparing smooth vs rough `*_roughness.png` on a wet asphalt road.
    if engine.desktop_ssr_active() || !cfg!(target_os = "android") {
        engine.set_reflection_quality(ReflectionQuality::High);
        engine.set_surface_wetness(1.0, 0.5, 0.5);
        for face in 0..6u8 {
            engine.begin_env_probe_face(face, [0.35, 0.65, 0.98, 1.0]);
            engine.end_env_probe_face();
        }
        let rough_high_tex = engine
            .upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: 2,
                    height: 2,
                    data: &[240, 255, 255, 255].repeat(4),
                }],
                false,
                false,
                TextureColorSpace::Linear,
            )
            .unwrap();
        let mut pbr_smooth_road = pbr_maps;
        pbr_smooth_road.mask = PBR_MAP_NORMAL | PBR_MAP_ROUGHNESS;
        let mut pbr_rough_road = pbr_smooth_road;
        pbr_rough_road.roughness_metallic = rough_high_tex;

        let road_view = look_at_z_up([0.0, 0.0, 2.5], [0.0, 14.0, 0.0]);
        let road_proj = perspective_d3d7(w as f32 / h as f32, 60.0_f32.to_radians(), 0.5, 100.0);
        let road_q = make_horizontal_quad(-12.0, 12.0, 1.0, 40.0, 0.0, [0.22, 0.22, 0.24, 1.0]);
        let sign_q = make_vertical_quad_y(-4.0, 4.0, 16.0, 0.0, 6.0, [0.3, 0.95, 1.0, 1.0]);
        let sem_wet = SemanticMaterial::from_class(
            SurfaceClass::Asphalt,
            SurfaceFlags::WET_SURFACE | SurfaceFlags::RECEIVES_SHADOW,
        );
        let sem_sign = SemanticMaterial::from_class(SurfaceClass::Emissive, SurfaceFlags::EMISSIVE);
        let render_prepass_pbr = |eng: &mut RenderEngine, maps: openkor_render::PbrTextureMaps| {
            eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.4, 1.0], 1.0, None);
            let mut st_r = base_lit_state(w, h, road_view, road_proj, sem_wet);
            st_r.stages[0] = StageState::default_stage(0);
            st_r.stages[0].texture = albedo_tex;
            st_r.pbr_maps = maps;
            let mut st_s = base_lit_state(w, h, road_view, road_proj, sem_sign);
            st_s.lighting_enable = false;

            let did_prepass = eng.begin_prepass();
            if did_prepass {
                eng.set_primary_camera_matrices(&road_view, &road_proj);
                eng.draw_3d(&st_r, &road_q, None).unwrap();
                eng.draw_3d(&st_s, &sign_q, None).unwrap();
                eng.end_prepass();
            }
            eng.begin_clustered_view(&ClusteredViewDesc {
                view_matrix: road_view,
                proj_matrix: road_proj,
                pixel_viewport: PixelViewport::full(w, h),
                near_z: 0.5,
                far_z: 100.0,
                sky_ambient: [0.18, 0.22, 0.30, 1.0],
                ground_ambient: [0.06, 0.06, 0.07, 1.0],
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &[side_light],
                local_lights: &[],
            });
            eng.draw_3d(&st_r, &road_q, None).unwrap();
            eng.draw_3d(&st_s, &sign_q, None).unwrap();
            eng.end_clustered_view();
            if did_prepass && eng.desktop_ssr_active() {
                eng.execute_ssr_pass();
            }
            eng.resolve_hdr_to_ldr();
            read_scene_rgba(eng)
        };
        let smooth_prepass = render_prepass_pbr(&mut engine, pbr_smooth_road);
        let rough_prepass = render_prepass_pbr(&mut engine, pbr_rough_road);
        assert_ne!(
            smooth_prepass, rough_prepass,
            "Desktop Prepass + SSR must reflect sidecar PBR roughness difference cleanly"
        );
        engine.destroy_texture(rough_high_tex);
    }

    bank.unload_cluster(&mut engine, cid);
    engine.destroy_texture(albedo_tex);
    assert_eq!(bank.cached_texture_count(), 0);
}
