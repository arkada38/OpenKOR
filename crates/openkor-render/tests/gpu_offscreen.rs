//! Deterministic offscreen `wgpu` GPU integration tests for `crates/openkor-render`.

use std::sync::{Mutex, MutexGuard};

use openkor_render::pixels::unpack_d3d_argb;
use openkor_render::{
    BlendFactor, ClearFlags, ClusteredViewDesc, CompareFunc, CullMode, DevRenderPassBypass,
    Draw2DBatchDesc, Draw3DState, FillMode, FilterMode, ForwardHemiViewDesc, HudTransform,
    LightDesc, LightType, LogicalViewport, MaterialDesc, OverlayVertex, PixelFormat, PixelViewport,
    PrimitiveType, Quad2DSource, ReadbackFormat, ReadbackSource, ReflectionQuality, RenderConfig,
    RenderDebugView, RenderEngine, ScissorRect, SemanticMaterial, SurfaceFlags, TexAddress,
    TextureColorSpace, TextureId, TextureMipLevel, TextureUploadDesc, Vertex2D, Vertex3D,
};

// Serialize offscreen GPU tests in-process: Mesa Lavapipe's LLVM JIT is not thread-safe
// across concurrent vkCreateInstance/device-creation calls from parallel cargo test threads.
static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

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

fn new_test_engine(w: u32, h: u32) -> LockedEngine {
    new_test_engine_msaa(w, h, 1)
}

fn new_test_engine_msaa(w: u32, h: u32, msaa_samples: u32) -> LockedEngine {
    let guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let engine = RenderEngine::new_offscreen(RenderConfig {
        width: w,
        height: h,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples,
        render_scale: 1.0,
        ..RenderConfig::default()
    })
    .expect("offscreen wgpu engine (hardware or software fallback) must initialize");
    LockedEngine {
        engine,
        _guard: guard,
    }
}

fn read_rgba(engine: &mut RenderEngine, source: ReadbackSource) -> Vec<u8> {
    let (w, h) = engine.scene_size();
    let mut out = vec![0u8; (w * h * 4) as usize];
    engine
        .readback(
            source,
            None,
            &mut out,
            w,
            h,
            (w * 4) as usize,
            ReadbackFormat::Rgba8,
        )
        .expect("RGBA8 readback must succeed");
    out
}

fn px_rgba(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let off = ((y * w + x) * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn rgba_u8(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

fn rhw_quad_strip(x0: f32, y0: f32, x1: f32, y1: f32, z: f32, color: [f32; 4]) -> [Vertex3D; 4] {
    let rgba = rgba_u8(color);
    [
        Vertex3D {
            pos: [x0, y0, z],
            color: rgba,
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
            ..Default::default()
        },
        Vertex3D {
            pos: [x1, y0, z],
            color: rgba,
            uv0: [1.0, 0.0],
            uv1: [1.0, 0.0],
            ..Default::default()
        },
        Vertex3D {
            pos: [x0, y1, z],
            color: rgba,
            uv0: [0.0, 1.0],
            uv1: [0.0, 1.0],
            ..Default::default()
        },
        Vertex3D {
            pos: [x1, y1, z],
            color: rgba,
            uv0: [1.0, 1.0],
            uv1: [1.0, 1.0],
            ..Default::default()
        },
    ]
}

fn base_rhw_state(w: u32, h: u32) -> Draw3DState {
    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleStrip,
        is_rhw: true,
        has_diffuse: true,
        pixel_viewport: PixelViewport::full(w, h),
        logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
        cull_mode: CullMode::None,
        z_enable: false,
        z_write_enable: false,
        ..Default::default()
    };
    st.stages[0].color_op = 2; // SELECTARG1
    st.stages[0].color_arg1 = 0; // DIFFUSE
    st.stages[0].alpha_op = 2;
    st.stages[0].alpha_arg1 = 0;
    st.stages[1].color_op = 1; // DISABLE
    st
}

#[test]
fn clear_subrect_color_only_and_depth_only_preserve_untouched_channels() {
    let mut engine = new_test_engine(128, 128);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 1.0, 1.0], 1.0, None);

    // Draw red quad at z = 0.2 covering whole target (writes depth = 0.2)
    let mut st = base_rhw_state(128, 128);
    st.z_enable = true;
    st.z_write_enable = true;
    st.z_func = CompareFunc::LessEqual;
    engine
        .draw_3d(
            &st,
            &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.2, [1.0, 0.0, 0.0, 1.0]),
            None,
        )
        .unwrap();

    // Depth-only sub-rect clear to 1.0 in left half [0..64): must preserve red color!
    engine.clear(
        ClearFlags::DEPTH,
        [0.0, 1.0, 0.0, 1.0],
        1.0,
        Some(ScissorRect {
            x: 0,
            y: 0,
            width: 64,
            height: 128,
        }),
    );

    // Draw green quad at z = 0.5: should pass ONLY in left half (where depth was cleared to 1.0)
    engine
        .draw_3d(
            &st,
            &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.5, [0.0, 1.0, 0.0, 1.0]),
            None,
        )
        .unwrap();

    // Color-only sub-rect clear to blue in top-right [64..128, 0..64): must preserve depth=0.2
    engine.clear(
        ClearFlags::COLOR,
        [0.0, 0.0, 1.0, 1.0],
        1.0,
        Some(ScissorRect {
            x: 64,
            y: 0,
            width: 64,
            height: 64,
        }),
    );
    // Draw yellow quad at z = 0.4 over top-right: must be REJECTED because depth remained 0.2!
    engine
        .draw_3d(
            &st,
            &rhw_quad_strip(64.0, 0.0, 128.0, 64.0, 0.4, [1.0, 1.0, 0.0, 1.0]),
            None,
        )
        .unwrap();

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    // `ResolveLinear` (`k = 0.95`) maps linear `1.0` to `0.975` linear (`252/255` sRGB).
    assert_eq!(px_rgba(&rgba, 128, 32, 64), [0, 252, 0, 255]); // depth-cleared -> green won
    assert_eq!(px_rgba(&rgba, 128, 96, 96), [252, 0, 0, 255]); // untouched bottom-right -> red
    assert_eq!(px_rgba(&rgba, 128, 96, 32), [0, 0, 252, 255]); // color-cleared top-right, depth kept -> blue
}

#[test]
fn xyz_depth_cull_modes_and_coplanar_decal_bias() {
    let mut engine = new_test_engine(160, 120);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);

    // Verify CullMode::Cw vs CullMode::Ccw on a visually CCW NDC triangle (A=(-0.5,-0.5), B=(0.5,-0.5), C=(0,0.5))
    let ccw_tri = [
        Vertex3D {
            pos: [-0.5, -0.5, 0.5],
            color: [0, 255, 0, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.5, -0.5, 0.5],
            color: [0, 255, 0, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.0, 0.5, 0.5],
            color: [0, 255, 0, 255],
            ..Default::default()
        },
    ];

    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleList,
        is_rhw: false,
        pixel_viewport: PixelViewport::full(160, 120),
        ..Default::default()
    };
    st.stages[0].color_op = 2;
    st.stages[0].color_arg1 = 0;

    // D3DCULL_CCW (culls CCW front faces) -> should NOT draw ccw_tri
    st.cull_mode = CullMode::Ccw;
    engine.draw_3d(&st, &ccw_tri, None).unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 160, 80, 60), [0, 0, 0, 255]);

    // D3DCULL_CW (culls CW back faces, keeps CCW front faces) -> MUST draw ccw_tri
    st.cull_mode = CullMode::Cw;
    engine.draw_3d(&st, &ccw_tri, None).unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 160, 80, 60), [0, 252, 0, 255]);

    // Coplanar decal with `SurfaceFlags::IS_DECAL` + ZENABLE && !ZWRITEENABLE must win via DepthBiasState
    st.z_enable = true;
    st.z_write_enable = false;
    st.z_func = CompareFunc::LessEqual;
    st.semantic_material = SemanticMaterial {
        flags: SurfaceFlags::IS_DECAL,
        ..SemanticMaterial::default()
    };
    let mut red_decal = ccw_tri;
    for v in &mut red_decal {
        v.color = [255, 0, 0, 255];
    }
    engine.draw_3d(&st, &red_decal, None).unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 160, 80, 60), [252, 0, 0, 255]);
}

#[test]
fn rhw_logical_to_native_hud_transform_and_unclamped_mirrors() {
    let mut engine = new_test_engine(320, 240);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);

    // 1. Logical 800x600 mapped to native 320x240 with HudTransform (scale_x=0.5 around x=40)
    //    Logical [40..240] -> transformed [40..140] -> native [16..56]
    let mut st = base_rhw_state(320, 240);
    st.logical_viewport = LogicalViewport::new(0.0, 0.0, 800.0, 600.0);
    st.hud_xform = HudTransform {
        active: true,
        apply_to_viewport: false,
        src_anchor_x: 40.0,
        src_anchor_y: 0.0,
        dst_anchor_x: 40.0,
        dst_anchor_y: 0.0,
        scale_x: 0.5,
        scale_y: 1.0,
    };
    let quad = rhw_quad_strip(40.0, 100.0, 240.0, 300.0, 0.5, [0.8, 0.0, 0.4, 1.0]);
    engine.draw_3d(&st, &quad, None).unwrap();

    // 2. Top + left negative-overhang unclamped mirror viewport: x=-20, y=-10, w=60, h=40
    //    Visible portion is [0..40, 0..30]. Draw full-viewport green quad -> must cover [0..40, 0..30]
    let mut mirror_st = base_rhw_state(320, 240);
    mirror_st.pixel_viewport = PixelViewport {
        x: -20,
        y: -10,
        width: 60,
        height: 40,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    mirror_st.logical_viewport = LogicalViewport::new(0.0, 0.0, 100.0, 100.0);
    // Draw right-bottom quarter of logical mirror [50..100, 50..100]:
    // maps to unclamped screen [10..40, 10..30], strictly inside visible [0..40, 0..30]
    engine
        .draw_3d(
            &mirror_st,
            &rhw_quad_strip(50.0, 50.0, 100.0, 100.0, 0.5, [0.0, 1.0, 0.0, 1.0]),
            None,
        )
        .unwrap();

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    // Minimap quad inside scaled [16..56]: sRGB [204, 0, 102] stays within <= 1 LSB in ResolveLinear identity band!
    let p_in = px_rgba(&rgba, 320, 36, 80);
    assert!(
        (203..=205).contains(&p_in[0]) && p_in[1] == 0 && (101..=103).contains(&p_in[2]),
        "scaled quad pixel: {p_in:?}"
    );
    // Outside scaled width (logical x=200 -> native x=80): untouched black
    assert_eq!(px_rgba(&rgba, 320, 80, 80), [0, 0, 0, 255]);
    // Mirror visible quarter [10..40, 10..30]: green; [0..9, 0..9]: black; [45, 20]: black
    assert_eq!(px_rgba(&rgba, 320, 25, 20), [0, 252, 0, 255]);
    assert_eq!(px_rgba(&rgba, 320, 4, 4), [0, 0, 0, 255]);
    assert_eq!(px_rgba(&rgba, 320, 45, 20), [0, 0, 0, 255]);
}

#[test]
fn triangle_fan_strips_lines_points_and_blend_normalizations() {
    let mut engine = new_test_engine(128, 128);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);

    // Non-indexed TriangleFan pentagon covering center
    let mut st = base_rhw_state(128, 128);
    st.primitive = PrimitiveType::TriangleFan;
    let fan = [
        Vertex3D {
            pos: [64.0, 64.0, 0.5],
            color: [255, 0, 0, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [32.0, 32.0, 0.5],
            color: [255, 0, 0, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [96.0, 32.0, 0.5],
            color: [255, 0, 0, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [96.0, 96.0, 0.5],
            color: [255, 0, 0, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [32.0, 96.0, 0.5],
            color: [255, 0, 0, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [32.0, 32.0, 0.5],
            color: [255, 0, 0, 255],
            ..Default::default()
        },
    ];
    engine.draw_3d(&st, &fan, None).unwrap();

    // Indexed TriangleStrip with BothSrcAlpha (src=SrcAlpha, dst=InvSrcAlpha) over top-left
    st.primitive = PrimitiveType::TriangleStrip;
    st.alpha_blend_enable = true;
    st.src_blend = BlendFactor::BothSrcAlpha;
    st.dst_blend = BlendFactor::Zero;
    let strip = rhw_quad_strip(32.0, 32.0, 96.0, 64.0, 0.5, [0.0, 1.0, 0.0, 0.5]);
    engine.draw_3d(&st, &strip, Some(&[0, 1, 2, 3])).unwrap();

    // LineList & PointList with SrcAlphaSat dst (must normalize cleanly without wgpu panic)
    st.primitive = PrimitiveType::LineList;
    st.src_blend = BlendFactor::SrcAlpha;
    st.dst_blend = BlendFactor::SrcAlphaSat;
    st.fill_mode = FillMode::Wireframe;
    let line = [
        Vertex3D {
            pos: [10.0, 110.0, 0.5],
            color: [0, 0, 255, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [118.0, 110.0, 0.5],
            color: [0, 0, 255, 255],
            ..Default::default()
        },
    ];
    engine.draw_3d(&st, &line, None).unwrap();

    st.primitive = PrimitiveType::PointList;
    engine
        .draw_3d(
            &st,
            &[Vertex3D {
                pos: [10.0, 10.0, 0.5],
                color: [255, 255, 255, 255],
                ..Default::default()
            }],
            None,
        )
        .unwrap();

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    // Bottom half of fan: pure red through ResolveLinear (`252`)
    assert_eq!(px_rgba(&rgba, 128, 64, 80), [252, 0, 0, 255]);
    // Top half of fan blended 50% linear green over linear red: `0.5` linear -> `linear_to_srgb(0.5) ~= 188`
    let blended = px_rgba(&rgba, 128, 64, 48);
    assert!(
        (184..=192).contains(&blended[0]) && (184..=192).contains(&blended[1]),
        "linear 50% blend must resolve near sRGB 188: {blended:?}"
    );
}

#[test]
fn opposing_spotlights_and_two_stage_combiner_with_planar_road_reflection() {
    let mut engine = new_test_engine(320, 240);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);

    let view_mat = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    let proj_mat = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.333, 0.0, 0.0, //
        0.0, 0.0, 1.01, 1.0, //
        0.0, 0.0, -1.01, 0.0, //
    ];

    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleStrip,
        is_rhw: false,
        has_normal: true,
        pixel_viewport: PixelViewport::full(320, 240),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        z_enable: false,
        lighting_enable: true,
        color_vertex: false,
        global_ambient: [0.0, 0.0, 0.0, 1.0],
        material: MaterialDesc::default(),
        ..Default::default()
    };
    st.stages[0].color_op = 2;
    st.stages[0].color_arg1 = 0; // DIFFUSE
    st.stages[1].color_op = 1;

    st.light_count = 2;
    st.lights[0] = LightDesc {
        kind: LightType::Spot,
        position: [0.0, 9.0, 0.0],
        direction: [-1.0, 0.0, 0.0],
        diffuse: [1.0, 0.0, 0.0, 1.0],
        ambient: [0.5, 0.0, 0.0, 1.0],
        attenuation: [1.0, 0.0, 0.0],
        range: 50.0,
        falloff: 1.0,
        theta: 0.52,
        phi: 1.57,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };
    st.lights[1] = LightDesc {
        kind: LightType::Spot,
        position: [0.0, 9.0, 0.0],
        direction: [1.0, 0.0, 0.0],
        diffuse: [0.0, 0.0, 1.0, 1.0],
        ambient: [0.0, 0.0, 0.5, 1.0],
        attenuation: [1.0, 0.0, 0.0],
        range: 50.0,
        falloff: 1.0,
        theta: 0.52,
        phi: 1.57,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };

    let make_wall = |x0: f32, x1: f32| -> [Vertex3D; 4] {
        let n = [0.0, -1.0, 0.0];
        [
            Vertex3D {
                pos: [x0, 10.0, -1.5],
                normal: n,
                ..Default::default()
            },
            Vertex3D {
                pos: [x1, 10.0, -1.5],
                normal: n,
                ..Default::default()
            },
            Vertex3D {
                pos: [x0, 10.0, 1.5],
                normal: n,
                ..Default::default()
            },
            Vertex3D {
                pos: [x1, 10.0, 1.5],
                normal: n,
                ..Default::default()
            },
        ]
    };
    engine.draw_3d(&st, &make_wall(-9.0, -3.0), None).unwrap();
    engine.draw_3d(&st, &make_wall(-0.4, 0.4), None).unwrap();
    engine.draw_3d(&st, &make_wall(3.0, 9.0), None).unwrap();

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    let left = px_rgba(&rgba, 320, 64, 120);
    let mid = px_rgba(&rgba, 320, 160, 120);
    let right = px_rgba(&rgba, 320, 256, 120);
    assert!(
        left[0] > 80 && left[2] == 0,
        "left must be pure red: {left:?}"
    );
    assert_eq!(mid, [0, 0, 0, 255], "center outside cones must be black");
    assert!(
        right[2] > 80 && right[0] == 0,
        "right must be pure blue: {right:?}"
    );

    // Uphill mat_refl_road planar reflection test (matching test_platform_sdl.cpp #13)
    let mut ring_px = vec![0u8; 16 * 16 * 2];
    for y in 0..16 {
        for x in 0..16 {
            let center = (5..=10).contains(&x) && (5..=10).contains(&y);
            let px: u16 = if center { 0x0000 } else { 0xFFFF };
            let off = (y * 16 + x) * 2;
            ring_px[off..off + 2].copy_from_slice(&px.to_le_bytes());
        }
    }
    let refl_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 16,
                height: 16,
                pitch: 32,
                data: &ring_px,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgb565,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let mut road_st = Draw3DState {
        primitive: PrimitiveType::TriangleStrip,
        pixel_viewport: PixelViewport::full(320, 240),
        view_matrix: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, -2.6, 0.0, 1.0, //
        ],
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        lighting_enable: false,
        ..Default::default()
    };
    road_st.stages[0].color_op = 2; // SELECTARG1
    road_st.stages[0].color_arg1 = 0; // DIFFUSE
    road_st.stages[1].texture = refl_tex;
    road_st.stages[1].color_op = 7; // ADD
    road_st.stages[1].color_arg1 = 2; // TEXTURE
    road_st.stages[1].color_arg2 = 1; // CURRENT
    road_st.stages[1].address_u = TexAddress::Clamp;
    road_st.stages[1].address_v = TexAddress::Clamp;
    road_st.stages[1].planar_refl_active = true;
    road_st.stages[1].planar_refl_scale = [0.07, 0.07];

    let road_quad = [
        Vertex3D {
            pos: [-4.0, 5.0, 1.0],
            color: [0, 0, 255, 255],
            uv1: [50.0, 50.0],
            ..Default::default()
        },
        Vertex3D {
            pos: [4.0, 5.0, 1.0],
            color: [0, 0, 255, 255],
            uv1: [50.0, 50.0],
            ..Default::default()
        },
        Vertex3D {
            pos: [-4.0, 15.0, 4.5],
            color: [0, 0, 255, 255],
            uv1: [50.0, 50.0],
            ..Default::default()
        },
        Vertex3D {
            pos: [4.0, 15.0, 4.5],
            color: [0, 0, 255, 255],
            uv1: [50.0, 50.0],
            ..Default::default()
        },
    ];
    engine.draw_3d(&road_st, &road_quad, None).unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    let uphill = px_rgba(&rgba, 320, 160, 120);
    assert_eq!(
        uphill,
        [0, 0, 252, 255],
        "stabilized planar reflection must sample dark center"
    );

    // Stage-0 DISABLE cascade termination: stage 1 must NOT apply even if stage 1 has ADD + texture
    road_st.stages[0].color_op = 1; // DISABLE
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let mut red_road = road_quad;
    for v in &mut red_road {
        v.color = [255, 0, 0, 255];
    }
    engine.draw_3d(&road_st, &red_road, None).unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 320, 160, 120), [252, 0, 0, 255]);
    engine.destroy_texture(refl_tex);
}

#[test]
fn sharp_2d_clamp_xrgb_vs_argb_cutout_dilation_texture_recreate_and_many_draws() {
    let mut engine = new_test_engine(320, 240);

    // 1. Sharp-2D sub-rect UV clamp: 4x4 RGB565 (left 2 cols green, right 2 cols red)
    let mut atlas = Vec::new();
    for _y in 0..4 {
        for x in 0..4 {
            let px: u16 = if x < 2 { 0x07E0 } else { 0xF800 };
            atlas.extend_from_slice(&px.to_le_bytes());
        }
    }
    let tex_id = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 4,
                height: 4,
                pitch: 8,
                data: &atlas,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgb565,
                color_key: Some(0),
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();

    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    // Blit left sub-rect [0..2, 0..4] onto [80..96, 40..56] with UV clamp [0.125, 0.125, 0.375, 0.875]
    let uv_clamp = [0.5 / 4.0, 0.5 / 4.0, 1.5 / 4.0, 3.5 / 4.0];
    let mk = |x: f32, y: f32, u: f32, v: f32| Vertex2D {
        pos: [x, y],
        uv: [u, v],
        color: [255, 255, 255, 255],
        uv_clamp,
    };
    let quad = [
        mk(80.0, 40.0, 0.0, 0.0),
        mk(96.0, 40.0, 0.5, 0.0),
        mk(80.0, 56.0, 0.0, 1.0),
        mk(80.0, 56.0, 0.0, 1.0),
        mk(96.0, 40.0, 0.5, 0.0),
        mk(96.0, 56.0, 0.5, 1.0),
    ];
    engine.draw_2d_quads(
        &Draw2DBatchDesc {
            source: Quad2DSource::Texture(tex_id),
            filter: FilterMode::Linear,
            color_key: true,
            sharp_2d: true,
            output_box: ScissorRect {
                x: 0,
                y: 0,
                width: 320,
                height: 240,
            },
            logical_width: 320,
            logical_height: 240,
        },
        &quad,
    );
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    let right_edge = px_rgba(&rgba, 320, 95, 48);
    assert!(
        right_edge[1] >= 250 && right_edge[0] == 0,
        "uSharp2D sub-rect UV clamp must prevent red neighbor bleed: {right_edge:?}"
    );

    // 2. Re-upload SAME TextureId with new dimensions (2x2 opaque blue) -> bind-group cache must update!
    let blue_xrgb: Vec<u8> = [0x0000_00FFu32; 4]
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .collect();
    let tex_id2 = engine
        .upload_texture(
            tex_id,
            &[TextureMipLevel {
                width: 2,
                height: 2,
                pitch: 8,
                data: &blue_xrgb,
            }],
            TextureUploadDesc {
                format: PixelFormat::Xrgb8888,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();
    assert_eq!(tex_id2, tex_id);

    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let full_q = [
        mk(0.0, 0.0, 0.0, 0.0),
        mk(320.0, 0.0, 1.0, 0.0),
        mk(0.0, 240.0, 0.0, 1.0),
        mk(0.0, 240.0, 0.0, 1.0),
        mk(320.0, 0.0, 1.0, 0.0),
        mk(320.0, 240.0, 1.0, 1.0),
    ];
    engine.draw_2d_quads(
        &Draw2DBatchDesc {
            source: Quad2DSource::Texture(tex_id),
            filter: FilterMode::Nearest,
            color_key: false,
            sharp_2d: false,
            output_box: ScissorRect {
                x: 0,
                y: 0,
                width: 320,
                height: 240,
            },
            logical_width: 320,
            logical_height: 240,
        },
        &full_q,
    );
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        px_rgba(&rgba, 320, 160, 120),
        [0, 0, 252, 255],
        "XRGB8888 with zero high byte must render opaque blue and invalidate cached bind group"
    );

    // 3. >60 draws in a SINGLE flush (>64 KB dynamic uniform buffer staging test!)
    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let st = base_rhw_state(320, 240);
    for i in 0..80u32 {
        let col = if i == 79 {
            [0.0, 1.0, 0.0, 1.0]
        } else {
            [0.0, 0.0, 0.5, 1.0]
        };
        engine
            .draw_3d(
                &st,
                &rhw_quad_strip(100.0, 80.0, 220.0, 160.0, 0.5, col),
                None,
            )
            .unwrap();
    }
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        px_rgba(&rgba, 320, 160, 120),
        [0, 252, 0, 255],
        "80 draws (>112 KB dynamic uniforms) in one flush must render cleanly"
    );
    engine.destroy_texture(tex_id);
}

#[test]
fn snapshot_downsampled_readback_2d_letterbox_overlay_and_lifecycle() {
    let mut engine = new_test_engine(640, 360); // 16:9 native target
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);

    // Draw split scene: left half red, right half green -> capture GrabbedScene -> overwrite with blue
    let st = base_rhw_state(640, 360);
    engine
        .draw_3d(
            &st,
            &rhw_quad_strip(0.0, 0.0, 320.0, 360.0, 0.5, [1.0, 0.0, 0.0, 1.0]),
            None,
        )
        .unwrap();
    engine
        .draw_3d(
            &st,
            &rhw_quad_strip(320.0, 0.0, 640.0, 360.0, 0.5, [0.0, 1.0, 0.0, 1.0]),
            None,
        )
        .unwrap();
    engine.snapshot_scene();
    assert!(engine.has_grabbed_scene());

    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 1.0, 1.0], 1.0, None);

    // Downsampled RGB565 readback from GrabbedScene (640x360 -> 320x180) must retain red | green!
    let mut rb565 = vec![0u8; 320 * 180 * 2];
    engine
        .readback_downsampled(
            ReadbackSource::GrabbedScene,
            None,
            &mut rb565,
            320,
            180,
            640,
            ReadbackFormat::Rgb565,
        )
        .unwrap();
    let left_px = u16::from_le_bytes([rb565[(90 * 320 + 80) * 2], rb565[(90 * 320 + 80) * 2 + 1]]);
    let right_px =
        u16::from_le_bytes([rb565[(90 * 320 + 240) * 2], rb565[(90 * 320 + 240) * 2 + 1]]);
    assert_eq!(left_px, 0xF800);
    assert_eq!(right_px, 0x07E0);

    // 2D 8bpp paletted presentation on 640x360 (16:9) -> 4:3 centered [80..560, 0..360], pillarbox black
    let mut pal = [[0u8, 0, 0, 255]; 256];
    pal[7] = [255, 128, 0, 255];
    let fb8 = vec![7u8; 320 * 240];
    engine
        .present_2d(&fb8, 320, 240, 320, PixelFormat::Index8, Some(&pal), None)
        .unwrap();

    // Pre-atlas overlay fallback (default 1x1 0xFF R8 atlas) + scissored green quad on left pillarbox
    let green_rgba = 0xFF00_FF00u32;
    let ov_verts = [
        OverlayVertex {
            x: 0.0,
            y: 0.0,
            u: 0.5,
            v: 0.5,
            rgba: green_rgba,
        },
        OverlayVertex {
            x: 80.0,
            y: 0.0,
            u: 0.5,
            v: 0.5,
            rgba: green_rgba,
        },
        OverlayVertex {
            x: 80.0,
            y: 80.0,
            u: 0.5,
            v: 0.5,
            rgba: green_rgba,
        },
        OverlayVertex {
            x: 0.0,
            y: 0.0,
            u: 0.5,
            v: 0.5,
            rgba: green_rgba,
        },
        OverlayVertex {
            x: 80.0,
            y: 80.0,
            u: 0.5,
            v: 0.5,
            rgba: green_rgba,
        },
        OverlayVertex {
            x: 0.0,
            y: 80.0,
            u: 0.5,
            v: 0.5,
            rgba: green_rgba,
        },
    ];
    engine.overlay_draw_triangles(
        &ov_verts,
        640,
        360,
        Some(ScissorRect {
            x: 0,
            y: 0,
            width: 40,
            height: 40,
        }),
    );
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 640, 20, 20), [0, 255, 0, 255]); // overlay inside scissor
    assert_eq!(px_rgba(&rgba, 640, 60, 60), [0, 0, 0, 255]); // clipped outside scissor -> black pillarbox
    assert_eq!(px_rgba(&rgba, 640, 320, 180), [255, 128, 0, 255]); // centered 4:3 8bpp image

    // Upload real 4x4 R8 glyph atlas (left half 255, right half 0) and verify alpha coverage
    let mut atlas_r8 = vec![0u8; 16];
    for y in 0..4 {
        atlas_r8[y * 4] = 255;
        atlas_r8[y * 4 + 1] = 255;
    }
    engine.overlay_upload_atlas_r8(4, 4, &atlas_r8).unwrap();
    let white = 0xFFFF_FFFFu32;
    let glyph_quad = [
        OverlayVertex {
            x: 100.0,
            y: 100.0,
            u: 0.0,
            v: 0.0,
            rgba: white,
        },
        OverlayVertex {
            x: 140.0,
            y: 100.0,
            u: 1.0,
            v: 0.0,
            rgba: white,
        },
        OverlayVertex {
            x: 140.0,
            y: 140.0,
            u: 1.0,
            v: 1.0,
            rgba: white,
        },
        OverlayVertex {
            x: 100.0,
            y: 100.0,
            u: 0.0,
            v: 0.0,
            rgba: white,
        },
        OverlayVertex {
            x: 140.0,
            y: 140.0,
            u: 1.0,
            v: 1.0,
            rgba: white,
        },
        OverlayVertex {
            x: 100.0,
            y: 140.0,
            u: 0.0,
            v: 1.0,
            rgba: white,
        },
    ];
    engine.overlay_draw_triangles(&glyph_quad, 640, 360, None);
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 640, 110, 120), [255, 255, 255, 255]); // glyph opaque left
    assert_eq!(px_rgba(&rgba, 640, 130, 120), [255, 128, 0, 255]); // glyph transparent right -> orange bg

    // Lifecycle: resize(0, 0) keeps valid target, suspend_surface + resize(320, 240) preserves textures
    let tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 2,
                height: 2,
                pitch: 8,
                data: &[255u8; 16],
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();
    engine.resize(0, 0);
    assert_eq!(engine.scene_size(), (640, 360));
    engine.suspend_surface();
    engine.resize(320, 240);
    assert_eq!(engine.scene_size(), (320, 240));
    assert!(engine.texture_info(tex).is_some());
    assert!(engine.present().is_ok());

    // Sanity check unpack_d3d_argb
    let c = unpack_d3d_argb(0xFF00_80FF);
    assert!((c[0] - 0.0).abs() < 1e-6 && (c[2] - 1.0).abs() < 1e-6 && (c[3] - 1.0).abs() < 1e-6);
}

#[test]
fn eight_lights_fog_modes_cutout_edge_dilation_argb_vs_xrgb_and_grabbed_blit() {
    let mut engine = new_test_engine(160, 120);

    // 1. 8 active lights (Directional + Point + Spot) + linear/exp/exp2 table fog + specular add
    let view_mat = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    let proj_mat = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.01, 1.0, //
        0.0, 0.0, -1.01, 0.0, //
    ];
    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleStrip,
        is_rhw: false,
        has_normal: true,
        has_specular: true,
        specular_enable: true,
        pixel_viewport: PixelViewport::full(160, 120),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        z_enable: false,
        lighting_enable: true,
        color_vertex: false,
        global_ambient: [0.0, 0.0, 0.0, 1.0],
        material: MaterialDesc::default(),
        light_count: 8,
        ..Default::default()
    };
    st.stages[0].color_op = 2;
    st.stages[0].color_arg1 = 0; // DIFFUSE
    st.stages[1].color_op = 1;
    for (i, light) in st.lights.iter_mut().enumerate() {
        *light = LightDesc {
            kind: if i % 2 == 0 {
                LightType::Directional
            } else {
                LightType::Point
            },
            position: [0.0, 0.0, 2.0],
            direction: [0.0, 0.0, 1.0],
            diffuse: [0.1, 0.0, 0.0, 1.0],
            ambient: [0.0; 4],
            attenuation: [1.0, 0.0, 0.0],
            range: 50.0,
            falloff: 1.0,
            theta: 0.5,
            phi: 1.0,
            grazing_lift: 0.0,
            ..LightDesc::default()
        };
    }
    let n = [0.0, 0.0, -1.0];
    let wall = [
        Vertex3D {
            pos: [-5.0, -5.0, 5.0],
            normal: n,
            ..Default::default()
        },
        Vertex3D {
            pos: [5.0, -5.0, 5.0],
            normal: n,
            ..Default::default()
        },
        Vertex3D {
            pos: [-5.0, 5.0, 5.0],
            normal: n,
            ..Default::default()
        },
        Vertex3D {
            pos: [5.0, 5.0, 5.0],
            normal: n,
            ..Default::default()
        },
    ];
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&st, &wall, None).unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    let lit = px_rgba(&rgba, 160, 80, 60);
    // Per-pixel linear lighting: 4 directional + 4 point lights directly overhead at (0,0,2)
    // hitting (0,0,5) with ndotl=1.0 -> 8 * srgb_to_linear(0.1) ~= 0.0802 -> sRGB ~80.
    assert!(
        (74..=86).contains(&lit[0]) && lit[1] == 0 && lit[2] == 0,
        "8 lights per-pixel linear lit result: {lit:?}"
    );
    // Off-center corner has smaller point-light ndotl than center (proves per-pixel evaluation).
    let corner_lit = px_rgba(&rgba, 160, 10, 10);
    assert!(
        lit[0] > corner_lit[0],
        "center pixel ({lit:?}) must be brighter than corner ({corner_lit:?}) under per-pixel point lights"
    );

    // Exercise Linear (3), Exp (1), Exp2 (2) table fog modes toward pure blue
    for fog_mode in [3u32, 1u32, 2u32] {
        st.fog_enable = true;
        st.fog_mode = fog_mode;
        st.fog_start = 0.0;
        st.fog_end = 10.0;
        st.fog_density = 0.25;
        st.fog_color = [0.0, 0.0, 1.0, 1.0];
        engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.draw_3d(&st, &wall, None).unwrap();
        let fogged = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 160, 80, 60);
        assert!(
            fogged[2] > 50 && fogged[0] < lit[0],
            "fog_mode={fog_mode} must blend toward blue fog: {fogged:?}"
        );
    }

    // 2. Edge-dilated RGB565 color-keyed cutout drawn with linear filter over white background:
    //    must have ZERO dark halo on transparent-to-white edge!
    //    Also tests alpha-test vs color-key precedence and ARGB8888 alpha preservation.
    let mut cutout = vec![0u8; 4 * 4 * 2];
    for y in 0..4 {
        for x in 0..4 {
            let px: u16 = if x < 2 { 0xFFFF } else { 0x0000 }; // left white, right black color-key
            let off = (y * 4 + x) * 2;
            cutout[off..off + 2].copy_from_slice(&px.to_le_bytes());
        }
    }
    let cutout_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 4,
                height: 4,
                pitch: 8,
                data: &cutout,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgb565,
                color_key: Some(0),
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();

    engine.clear(ClearFlags::COLOR, [1.0, 1.0, 1.0, 1.0], 1.0, None);
    let mut cut_st = base_rhw_state(160, 120);
    cut_st.stages[0].texture = cutout_tex;
    cut_st.stages[0].color_op = 2; // SELECTARG1
    cut_st.stages[0].color_arg1 = 2; // TEXTURE
    cut_st.stages[0].alpha_op = 2;
    cut_st.stages[0].alpha_arg1 = 2;
    cut_st.stages[0].mag_filter = FilterMode::Linear;
    cut_st.stages[0].min_filter = FilterMode::Linear;
    cut_st.color_key_enable = true;
    cut_st.alpha_blend_enable = true;
    // Also exercise BothInvSrcAlpha pipeline path on GPU (src=InvSrcAlpha, dst=SrcAlpha)
    cut_st.src_blend = BlendFactor::BothInvSrcAlpha;
    cut_st.dst_blend = BlendFactor::Zero;
    engine
        .draw_3d(
            &cut_st,
            &rhw_quad_strip(0.0, 0.0, 160.0, 120.0, 0.5, [1.0; 4]),
            None,
        )
        .unwrap();
    engine.clear(ClearFlags::COLOR, [1.0, 1.0, 1.0, 1.0], 1.0, None);
    // Standard SrcAlpha/InvSrcAlpha to verify white cutout over white bg has zero dark halo
    cut_st.src_blend = BlendFactor::SrcAlpha;
    cut_st.dst_blend = BlendFactor::InvSrcAlpha;
    engine
        .draw_3d(
            &cut_st,
            &rhw_quad_strip(0.0, 0.0, 160.0, 120.0, 0.5, [1.0; 4]),
            None,
        )
        .unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    // Scan middle row across the white/transparent seam: every pixel must remain bright white (no dark halo!)
    for x in 0..160 {
        let p = px_rgba(&rgba, 160, x, 60);
        assert!(
            p[0] >= 250 && p[1] >= 250 && p[2] >= 250,
            "edge dilation must prevent dark cutout halo at x={x}: {p:?}"
        );
    }

    // ARGB8888 with alpha=0 must be discarded under alpha_test (unlike XRGB8888 which forces alpha=255)
    let argb_zero: Vec<u8> = [0x00FF_0000u32; 4]
        .iter()
        .flat_map(|p| p.to_le_bytes())
        .collect();
    let argb_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 2,
                height: 2,
                pitch: 8,
                data: &argb_zero,
            }],
            TextureUploadDesc {
                format: PixelFormat::Argb8888,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();
    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 1.0, 1.0], 1.0, None);
    cut_st.stages[0].texture = argb_tex;
    cut_st.color_key_enable = false;
    cut_st.alpha_blend_enable = false;
    cut_st.alpha_test_enable = true;
    cut_st.alpha_func = CompareFunc::Greater;
    cut_st.alpha_ref = 128;
    engine
        .draw_3d(
            &cut_st,
            &rhw_quad_strip(0.0, 0.0, 160.0, 120.0, 0.5, [1.0; 4]),
            None,
        )
        .unwrap();
    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        px_rgba(&rgba, 160, 80, 60),
        [0, 0, 252, 255],
        "ARGB8888 alpha=0 must be discarded by alpha-test"
    );

    // 3. Snapshot + draw_2d_quads(Quad2DSource::GrabbedScene) + 16bpp RGB565 present_2d
    engine.snapshot_scene();
    engine.clear(ClearFlags::COLOR, [1.0, 0.0, 0.0, 1.0], 1.0, None);
    let mk = |x: f32, y: f32, u: f32, v: f32| Vertex2D {
        pos: [x, y],
        uv: [u, v],
        color: [255, 255, 255, 255],
        uv_clamp: [0.0, 0.0, 1.0, 1.0],
    };
    let full_q = [
        mk(0.0, 0.0, 0.0, 0.0),
        mk(160.0, 0.0, 1.0, 0.0),
        mk(0.0, 120.0, 0.0, 1.0),
        mk(0.0, 120.0, 0.0, 1.0),
        mk(160.0, 0.0, 1.0, 0.0),
        mk(160.0, 120.0, 1.0, 1.0),
    ];
    engine.draw_2d_quads(
        &Draw2DBatchDesc {
            source: Quad2DSource::GrabbedScene,
            filter: FilterMode::Nearest,
            color_key: false,
            sharp_2d: false,
            output_box: ScissorRect {
                x: 0,
                y: 0,
                width: 160,
                height: 120,
            },
            logical_width: 160,
            logical_height: 120,
        },
        &full_q,
    );
    let grabbed_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 160, 80, 60);
    assert!(
        grabbed_px[0] == 0 && grabbed_px[1] == 0 && grabbed_px[2] >= 248,
        "GrabbedScene 2D blit must restore blue snapshot over red scene: {grabbed_px:?}"
    );

    // 16bpp RGB565 present_2d
    let mut fb16 = vec![0u8; 80 * 60 * 2];
    for chunk in fb16.as_chunks_mut::<2>().0 {
        chunk.copy_from_slice(&0x07E0u16.to_le_bytes()); // pure green
    }
    engine
        .present_2d(&fb16, 80, 60, 160, PixelFormat::Rgb565, None, None)
        .unwrap();
    assert_eq!(
        px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 160, 80, 60),
        [0, 255, 0, 255],
        "16bpp RGB565 present_2d must display green"
    );

    engine.destroy_texture(cutout_tex);
    engine.destroy_texture(argb_tex);
}

#[test]
fn review_regressions_z_disabled_no_write_mip_lod_clamp_tci_projected_and_cropped_downsample() {
    let mut engine = new_test_engine(128, 128);

    // 1. Regression #1: z_enable=false with z_write_enable=true MUST NOT overwrite stored depth!
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let mut z_st = base_rhw_state(128, 128);
    z_st.z_enable = true;
    z_st.z_write_enable = true;
    z_st.z_func = CompareFunc::LessEqual;
    // Write red quad at z = 0.7 into depth buffer
    engine
        .draw_3d(
            &z_st,
            &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.7, [1.0, 0.0, 0.0, 1.0]),
            None,
        )
        .unwrap();
    // Draw blue HUD quad at z = 0.1 with z_enable = false, z_write_enable = true:
    // color becomes blue, but stored depth MUST remain 0.7 (not overwritten with 0.1)!
    let mut no_z_st = z_st.clone();
    no_z_st.z_enable = false;
    no_z_st.z_write_enable = true;
    engine
        .draw_3d(
            &no_z_st,
            &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.1, [0.0, 0.0, 1.0, 1.0]),
            None,
        )
        .unwrap();
    // Now draw green quad at z = 0.5 with z_enable = true: must PASS (0.5 <= 0.7)!
    engine
        .draw_3d(
            &z_st,
            &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.5, [0.0, 1.0, 0.0, 1.0]),
            None,
        )
        .unwrap();
    assert_eq!(
        px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64),
        [0, 252, 0, 255],
        "z_enable=false must not overwrite depth buffer even when z_write_enable=true"
    );

    // 2. Regression #3 + #7b: Multi-level explicit mip chain (level 0 red, level 1..4 green):
    //    shrunk 4x4 quad covering 16x16 texture must sample level 0 (RED) when mip_enabled=false
    //    and lower mip (GREEN) when mip_enabled=true. Also exercises auto generate_mipmaps=true.
    let mut mip0 = vec![0u8; 16 * 16 * 4];
    for px in mip0.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[255, 0, 0, 255]);
    }
    let make_green = |w: u32, h: u32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for px in buf.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[0, 255, 0, 255]);
        }
        buf
    };
    let mip1 = make_green(8, 8);
    let mip2 = make_green(4, 4);
    let mip3 = make_green(2, 2);
    let mip4 = make_green(1, 1);
    let mip_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[
                TextureMipLevel {
                    width: 16,
                    height: 16,
                    pitch: 64,
                    data: &mip0,
                },
                TextureMipLevel {
                    width: 8,
                    height: 8,
                    pitch: 32,
                    data: &mip1,
                },
                TextureMipLevel {
                    width: 4,
                    height: 4,
                    pitch: 16,
                    data: &mip2,
                },
                TextureMipLevel {
                    width: 2,
                    height: 2,
                    pitch: 8,
                    data: &mip3,
                },
                TextureMipLevel {
                    width: 1,
                    height: 1,
                    pitch: 4,
                    data: &mip4,
                },
            ],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();

    let mut mip_st = base_rhw_state(128, 128);
    mip_st.stages[0].texture = mip_tex;
    mip_st.stages[0].color_op = 2; // SELECTARG1
    mip_st.stages[0].color_arg1 = 2; // TEXTURE
    mip_st.stages[0].mag_filter = FilterMode::Linear;
    mip_st.stages[0].min_filter = FilterMode::Linear;
    mip_st.stages[0].mip_enabled = false;
    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    // 2x2 screen quad sampling full [0..1] UV of 16x16 texture -> LOD ~ 3.0
    engine
        .draw_3d(
            &mip_st,
            &rhw_quad_strip(10.0, 10.0, 12.0, 12.0, 0.5, [1.0; 4]),
            None,
        )
        .unwrap();
    let no_mip_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 11, 11);
    assert_eq!(
        no_mip_px,
        [252, 0, 0, 255],
        "mip_enabled=false must clamp LOD to 0 and sample red base mip"
    );

    mip_st.stages[0].mip_enabled = true;
    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(
            &mip_st,
            &rhw_quad_strip(10.0, 10.0, 12.0, 12.0, 0.5, [1.0; 4]),
            None,
        )
        .unwrap();
    let with_mip_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 11, 11);
    assert!(
        with_mip_px[1] > 200 && with_mip_px[0] < 50,
        "mip_enabled=true on minified quad must sample green lower mip: {with_mip_px:?}"
    );

    // Auto-generated CPU mipmaps path (RGB565 opaque 8x8 -> 4 mip levels)
    let auto_buf = vec![0xFFu8; 8 * 8 * 2];
    let auto_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 8,
                height: 8,
                pitch: 16,
                data: &auto_buf,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgb565,
                color_key: None,
                palette: None,
                generate_mipmaps: true,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();
    assert_eq!(engine.texture_info(auto_tex), Some((8, 8, 4, false)));

    // 3. Regression #7a: eval_stage_uv TEXCOORDINDEX (CAMERASPACENORMAL 0x10000) + D3DTTFF_PROJECTED
    //    2x2 texture: left half (u < 0.5) blue, right half (u >= 0.5) yellow.
    //    With normal=(0.6, 0, 0) and tex_matrix scaling (x,y,1) by (2, 1, 2) projected -> u = (1.2)/(2.0) = 0.6 -> YELLOW!
    let tci_pixels: [u8; 16] = [
        0, 0, 255, 255, 255, 255, 0, 255, // row 0: blue, yellow
        0, 0, 255, 255, 255, 255, 0, 255, // row 1: blue, yellow
    ];
    let tci_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 2,
                height: 2,
                pitch: 8,
                data: &tci_pixels,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();
    let mut tci_st = Draw3DState {
        primitive: PrimitiveType::TriangleStrip,
        is_rhw: false,
        has_normal: true,
        pixel_viewport: PixelViewport::full(128, 128),
        cull_mode: CullMode::None,
        z_enable: false,
        lighting_enable: false,
        ..Default::default()
    };
    tci_st.stages[0].texture = tci_tex;
    tci_st.stages[0].color_op = 2; // SELECTARG1
    tci_st.stages[0].color_arg1 = 2; // TEXTURE
    tci_st.stages[0].tex_coord_index = 0x0001_0000; // D3DTSS_TCI_CAMERASPACENORMAL
    tci_st.stages[0].tex_transform_flags = 0x0100 | 3; // D3DTTFF_PROJECTED | COUNT3
    // Column-major matrix in uniform storage matching D3D7 row-vector upload (see shaders.rs):
    // col0 = [2, 0, 0, 0], col1 = [0, 1, 0, 0], col2 = [0, 0, 0, 0], col3 = [0.2, 0.5, 2.0, 1]
    // For view_norm=(1, 0, 0): res = (2*1 + 0.2, 0.5, 2.0) -> projected u = 2.2/2.0 clamped -> right half YELLOW!
    tci_st.stages[0].tex_matrix = [
        2.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 0.0, //
        0.2, 0.5, 2.0, 1.0, //
    ];
    tci_st.stages[0].address_u = TexAddress::Clamp;
    tci_st.stages[0].address_v = TexAddress::Clamp;
    let n_x = [1.0, 0.0, 0.0];
    let tci_quad = [
        Vertex3D {
            pos: [-1.0, -1.0, 0.5],
            normal: n_x,
            ..Default::default()
        },
        Vertex3D {
            pos: [1.0, -1.0, 0.5],
            normal: n_x,
            ..Default::default()
        },
        Vertex3D {
            pos: [-1.0, 1.0, 0.5],
            normal: n_x,
            ..Default::default()
        },
        Vertex3D {
            pos: [1.0, 1.0, 0.5],
            normal: n_x,
            ..Default::default()
        },
    ];
    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&tci_st, &tci_quad, None).unwrap();
    assert_eq!(
        px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64),
        [252, 252, 0, 255],
        "TCI_CAMERASPACENORMAL + D3DTTFF_PROJECTED must sample right yellow texel"
    );

    // 4. Regression #7c + #11: Cropped readback_downsampled(Some(...)) + upfront validation
    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let solid_st = base_rhw_state(128, 128);
    // Paint bottom-right quadrant [64..128, 64..128] pure cyan
    engine
        .draw_3d(
            &solid_st,
            &rhw_quad_strip(64.0, 64.0, 128.0, 128.0, 0.5, [0.0, 1.0, 1.0, 1.0]),
            None,
        )
        .unwrap();
    let mut crop_out = vec![0u8; 16 * 16 * 4];
    engine
        .readback_downsampled(
            ReadbackSource::Scene,
            Some(ScissorRect {
                x: 64,
                y: 64,
                width: 64,
                height: 64,
            }),
            &mut crop_out,
            16,
            16,
            64,
            ReadbackFormat::Rgba8,
        )
        .unwrap();
    assert_eq!(px_rgba(&crop_out, 16, 8, 8), [0, 252, 252, 255]);

    // Undersized dst rejected upfront without panic
    let mut tiny = [0u8; 4];
    assert!(
        engine
            .readback_downsampled(
                ReadbackSource::Scene,
                None,
                &mut tiny,
                16,
                16,
                64,
                ReadbackFormat::Rgba8,
            )
            .is_err()
    );

    engine.destroy_texture(mip_tex);
    engine.destroy_texture(auto_tex);
    engine.destroy_texture(tci_tex);

    // 5. Offscreen set_vsync & splash surface no-ops work cleanly without a window surface
    assert!(!engine.has_splash_surface());
    engine.set_vsync(false);
    engine.set_vsync(true);
    engine.redraw_splash_surface(None).unwrap();
    engine.redraw_splash_surface(Some((128, 96))).unwrap();
    engine.destroy_splash_surface();
    assert!(!engine.has_splash_surface());
}

#[test]
fn full_frame_depth_only_clear_resets_depth_without_touching_color() {
    let mut engine = new_test_engine(64, 64);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 1.0, 1.0], 1.0, None);
    let st = Draw3DState {
        primitive: PrimitiveType::TriangleList,
        is_rhw: true,
        has_diffuse: true,
        pixel_viewport: PixelViewport::full(64, 64),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 64.0, 64.0),
        z_enable: true,
        z_write_enable: true,
        z_func: CompareFunc::LessEqual,
        cull_mode: CullMode::None,
        ..Default::default()
    };
    let mk_quad = |x0: f32, x1: f32, z: f32, color: [f32; 4]| {
        let rgba = rgba_u8(color);
        let v = |x: f32, y: f32| Vertex3D {
            pos: [x, y, z],
            color: rgba,
            ..Default::default()
        };
        [
            v(x0, 0.0),
            v(x1, 0.0),
            v(x1, 64.0),
            v(x0, 0.0),
            v(x1, 64.0),
            v(x0, 64.0),
        ]
    };
    // Close red quad across the full frame at z=0.2.
    engine
        .draw_3d(&st, &mk_quad(0.0, 64.0, 0.2, [1.0, 0.0, 0.0, 1.0]), None)
        .unwrap();
    // In-pass full-frame depth-only clear to 1.0; left half stays red, right half accepts z=0.8 green.
    engine.clear(ClearFlags::DEPTH, [0.0, 0.0, 0.0, 0.0], 1.0, None);
    engine
        .draw_3d(&st, &mk_quad(32.0, 64.0, 0.8, [0.0, 1.0, 0.0, 1.0]), None)
        .unwrap();

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 64, 16, 32), [252, 0, 0, 255]);
    assert_eq!(px_rgba(&rgba, 64, 48, 32), [0, 252, 0, 255]);
}

#[test]
fn auto_mip_enables_trilinear_filtering_only_for_opaque_mipped_textures() {
    let mut engine = new_test_engine(32, 32);
    let px = [0xFFu8; 16 * 16 * 4];
    let opaque_mipped = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 16,
                height: 16,
                pitch: 64,
                data: &px,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: true,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();
    let ckey_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 16,
                height: 16,
                pitch: 64,
                data: &px,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: Some(0),
                palette: None,
                generate_mipmaps: true,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();
    let single_mip = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 16,
                height: 16,
                pitch: 64,
                data: &px,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();

    let auto_mip = |id: TextureId| {
        engine
            .texture_info(id)
            .is_some_and(|(_, _, mips, has_ckey)| mips > 1 && !has_ckey)
    };
    assert!(auto_mip(opaque_mipped));
    assert!(!auto_mip(ckey_tex));
    assert!(!auto_mip(single_mip));
}

#[test]
fn indexed_draw_3d_supports_vertex_indices_above_u16_max() {
    let mut engine = new_test_engine(64, 64);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);

    // Build 65,540 vertices with a full-screen green triangle placed strictly at indices >= 65536.
    let mut verts = vec![Vertex3D::default(); 65_540];
    let mk_rhw = |x: f32, y: f32| Vertex3D {
        pos: [x, y, 0.5],
        normal: [0.0, 0.0, 1.0],
        color: [0, 255, 0, 255],
        uv0: [0.0, 0.0],
        uv1: [0.0, 0.0],
    };
    verts[65_536] = mk_rhw(0.0, 0.0);
    verts[65_537] = mk_rhw(64.0, 0.0);
    verts[65_538] = mk_rhw(64.0, 64.0);
    verts[65_539] = mk_rhw(0.0, 64.0);

    let st = Draw3DState {
        primitive: PrimitiveType::TriangleList,
        is_rhw: true,
        pixel_viewport: PixelViewport::full(64, 64),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 64.0, 64.0),
        cull_mode: CullMode::None,
        z_enable: false,
        z_write_enable: false,
        ..Draw3DState::default()
    };
    engine
        .draw_3d(
            &st,
            &verts,
            Some(&[65_536, 65_537, 65_538, 65_536, 65_538, 65_539]),
        )
        .expect("u32 indexed draw above u16::MAX");

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 64, 32, 32), [0, 252, 0, 255]);
}

#[test]
fn non_square_24bit_and_32bit_txr_uploads_and_generates_valid_mips() {
    use openkor_formats::txr::{TxrImage, TxrMipLevel, TxrPixelFormat};
    use openkor_render::upload_txr;

    let mut engine = new_test_engine(32, 32);

    // Non-square 64x16 opaque 24-bit Xrgb8888 (normalized to 4B BGRX) builds full mip chain down to 1x1 (7 mips).
    let txr_24_opaque = TxrImage {
        width: 64,
        height: 16,
        format: TxrPixelFormat::Xrgb8888,
        palette: None,
        mips: vec![TxrMipLevel {
            width: 64,
            height: 16,
            data: [0x20, 0x40, 0x80, 0x00].repeat(64 * 16),
        }],
    };
    let id_opaque = upload_txr(&mut engine, TextureId::INVALID, &txr_24_opaque, None, true)
        .expect("64x16 opaque");
    assert_eq!(engine.texture_info(id_opaque), Some((64, 16, 7, false)));

    // Non-square NPOT 30x12 color-keyed 24-bit Xrgb8888 preserves colorkey and keeps 1 mip.
    let id_ckey = upload_txr(
        &mut engine,
        TextureId::INVALID,
        &TxrImage {
            width: 30,
            height: 12,
            format: TxrPixelFormat::Xrgb8888,
            palette: None,
            mips: vec![TxrMipLevel {
                width: 30,
                height: 12,
                data: [0x00, 0x00, 0xFF, 0x00].repeat(30 * 12),
            }],
        },
        Some(0xF800),
        true,
    )
    .expect("30x12 colorkey");
    assert_eq!(engine.texture_info(id_ckey), Some((30, 12, 1, true)));

    // Non-square 30x12 32-bit Argb8888 with alpha channel uploads cleanly with 1 mip and no colorkey.
    let id_alpha = upload_txr(
        &mut engine,
        TextureId::INVALID,
        &TxrImage {
            width: 30,
            height: 12,
            format: TxrPixelFormat::Argb8888,
            palette: None,
            mips: vec![TxrMipLevel {
                width: 30,
                height: 12,
                data: [0x10, 0x20, 0x30, 0xC0].repeat(30 * 12),
            }],
        },
        Some(0xF800),
        true,
    )
    .expect("30x12 argb8888");
    assert_eq!(engine.texture_info(id_alpha), Some((30, 12, 1, false)));
}

#[test]
fn static_buffer_slab_only_flush_state_dedup_validation_and_active_destroy() {
    let mut engine = new_test_engine(128, 128);
    // Validation: empty slices and out-of-bounds indices must fail cleanly.
    assert!(matches!(
        engine.upload_static_buffer(&[], &[]),
        Err(openkor_render::RenderError::InvalidInput(_))
    ));
    let v_left = [
        Vertex3D {
            pos: [0.0, 0.0, 0.5],
            color: [255, 0, 0, 255],
            ..Vertex3D::default()
        },
        Vertex3D {
            pos: [64.0, 0.0, 0.5],
            color: [255, 0, 0, 255],
            ..Vertex3D::default()
        },
        Vertex3D {
            pos: [64.0, 128.0, 0.5],
            color: [255, 0, 0, 255],
            ..Vertex3D::default()
        },
        Vertex3D {
            pos: [0.0, 128.0, 0.5],
            color: [255, 0, 0, 255],
            ..Vertex3D::default()
        },
    ];
    assert!(matches!(
        engine.upload_static_buffer(&v_left, &[0, 1, 99]),
        Err(openkor_render::RenderError::InvalidInput(_))
    ));

    // Pack two colored sub-meshes into ONE StaticBufferId with pre-offset u32 indices (`base_vertex == 0`).
    let mut combined_verts = Vec::from(v_left);
    combined_verts.extend_from_slice(&[
        Vertex3D {
            pos: [64.0, 0.0, 0.5],
            color: [0, 255, 0, 255],
            ..Vertex3D::default()
        },
        Vertex3D {
            pos: [128.0, 0.0, 0.5],
            color: [0, 255, 0, 255],
            ..Vertex3D::default()
        },
        Vertex3D {
            pos: [128.0, 128.0, 0.5],
            color: [0, 255, 0, 255],
            ..Vertex3D::default()
        },
        Vertex3D {
            pos: [64.0, 128.0, 0.5],
            color: [0, 255, 0, 255],
            ..Vertex3D::default()
        },
    ]);
    let combined_idx: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let slab = engine
        .upload_static_buffer(&combined_verts, &combined_idx)
        .expect("upload static slab");
    assert_eq!(engine.active_static_buffer_count(), 1);

    // Draw strictly via `draw_3d_static` on a fresh engine where `buffers.scene_vb` is `None`!
    let staged_before = engine.total_staged_vertex_bytes();
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let mut st = base_rhw_state(128, 128);
    st.primitive = PrimitiveType::TriangleList;
    engine
        .draw_3d_static(&st, slab, 0, 6)
        .expect("draw left submesh");
    // Interleave ClearSubRect + DrawOverlay to exercise state-dedup invalidation before second static draw.
    engine.clear(
        ClearFlags::COLOR,
        [0.0, 0.0, 1.0, 1.0],
        1.0,
        Some(ScissorRect {
            x: 10,
            y: 10,
            width: 12,
            height: 12,
        }),
    );
    let ov = [
        OverlayVertex {
            x: 2.0,
            y: 2.0,
            u: 0.5,
            v: 0.5,
            rgba: 0xFFFF_FFFF,
        },
        OverlayVertex {
            x: 8.0,
            y: 2.0,
            u: 0.5,
            v: 0.5,
            rgba: 0xFFFF_FFFF,
        },
        OverlayVertex {
            x: 8.0,
            y: 8.0,
            u: 0.5,
            v: 0.5,
            rgba: 0xFFFF_FFFF,
        },
    ];
    engine.overlay_draw_triangles(&ov, 128, 128, None);
    engine
        .draw_3d_static(&st, slab, 6, 6)
        .expect("draw right submesh");

    // Destroy slab BEFORE explicit `flush()` — must flush in-flight draws cleanly!
    engine.destroy_static_buffer(slab);
    assert_eq!(engine.active_static_buffer_count(), 0);
    assert_eq!(
        engine.total_staged_vertex_bytes(),
        staged_before,
        "static-only draws must upload zero dynamic staging vertex bytes"
    );

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba, 128, 40, 64), [252, 0, 0, 255]);
    assert_eq!(px_rgba(&rgba, 128, 16, 16), [0, 0, 252, 255]);
    assert_eq!(px_rgba(&rgba, 128, 96, 64), [0, 252, 0, 255]);

    // Stale handle returns ResourceUnavailable without panicking.
    assert!(matches!(
        engine.draw_3d_static(&st, slab, 0, 6),
        Err(openkor_render::RenderError::ResourceUnavailable(_))
    ));
}

#[test]
fn msaa_4x_edges_snapshot_refraction_mirror_overlay_resize_and_clamping() {
    let mut engine = new_test_engine_msaa(128, 128, 4);

    let info = engine.adapter_info().clone();
    assert!(info.supports_msaa(1));
    assert_eq!(engine.msaa_samples(), info.resolve_msaa_samples(4));

    // Unsupported count (e.g. 8) clamps deterministically without error.
    let clamped_8 = engine.set_msaa_samples(8);
    assert_eq!(clamped_8, info.resolve_msaa_samples(4));
    // Requesting 2 clamps to highest supported <= 2 (`2` if supported, else `1`).
    let clamped_2 = engine.set_msaa_samples(2);
    assert_eq!(clamped_2, info.resolve_msaa_samples(2));

    // Restore to max supported (4x on hardware Metal/Vulkan/DX12).
    let eff = engine.set_msaa_samples(4);

    // Draw a diagonal red triangle over black background.
    let draw_diag = |eng: &mut RenderEngine| {
        eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut st = base_rhw_state(128, 128);
        st.primitive = PrimitiveType::TriangleList;
        let tri = [
            Vertex3D {
                pos: [16.0, 16.0, 0.5],
                color: [255, 0, 0, 255],
                ..Vertex3D::default()
            },
            Vertex3D {
                pos: [112.0, 32.0, 0.5],
                color: [255, 0, 0, 255],
                ..Vertex3D::default()
            },
            Vertex3D {
                pos: [32.0, 112.0, 0.5],
                color: [255, 0, 0, 255],
                ..Vertex3D::default()
            },
        ];
        eng.draw_3d(&st, &tri, None).unwrap();
    };

    draw_diag(&mut engine);
    // Exercise SnapshotScene, CaptureGlassRefraction, sub-rect mirror clear, 2D quads, and R8 overlay under MSAA.
    engine.snapshot_scene();
    assert!(engine.has_grabbed_scene());

    let glass_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 64,
                height: 64,
                pitch: 64 * 4,
                data: &vec![0u8; 64 * 64 * 4],
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();
    assert!(engine.capture_glass_refraction(glass_tex));

    // Sub-rect mirror clear + draw_2d_quads + R8 overlay on top.
    engine.clear(
        ClearFlags::COLOR_AND_DEPTH,
        [0.0, 0.0, 1.0, 1.0],
        1.0,
        Some(ScissorRect {
            x: 80,
            y: 80,
            width: 32,
            height: 32,
        }),
    );
    let q2d_desc = Draw2DBatchDesc {
        output_box: ScissorRect {
            x: 0,
            y: 0,
            width: 128,
            height: 128,
        },
        logical_width: 128,
        logical_height: 128,
        source: Quad2DSource::Solid,
        filter: FilterMode::Nearest,
        sharp_2d: false,
        color_key: false,
    };
    let q2d_verts = [
        Vertex2D {
            pos: [16.0, 96.0],
            color: [0, 255, 255, 255],
            ..Vertex2D::default()
        },
        Vertex2D {
            pos: [28.0, 96.0],
            color: [0, 255, 255, 255],
            ..Vertex2D::default()
        },
        Vertex2D {
            pos: [28.0, 108.0],
            color: [0, 255, 255, 255],
            ..Vertex2D::default()
        },
        Vertex2D {
            pos: [16.0, 96.0],
            color: [0, 255, 255, 255],
            ..Vertex2D::default()
        },
        Vertex2D {
            pos: [28.0, 108.0],
            color: [0, 255, 255, 255],
            ..Vertex2D::default()
        },
        Vertex2D {
            pos: [16.0, 108.0],
            color: [0, 255, 255, 255],
            ..Vertex2D::default()
        },
    ];
    engine.draw_2d_quads(&q2d_desc, &q2d_verts);

    let ov = [
        OverlayVertex {
            x: 0.0,
            y: 0.0,
            u: 0.5,
            v: 0.5,
            rgba: 0xFF00_FF00,
        },
        OverlayVertex {
            x: 12.0,
            y: 0.0,
            u: 0.5,
            v: 0.5,
            rgba: 0xFF00_FF00,
        },
        OverlayVertex {
            x: 12.0,
            y: 12.0,
            u: 0.5,
            v: 0.5,
            rgba: 0xFF00_FF00,
        },
    ];
    engine.overlay_draw_triangles(&ov, 128, 128, None);

    let rgba_msaa = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&rgba_msaa, 128, 96, 96), [0, 0, 252, 255]); // mirror clear
    assert_eq!(px_rgba(&rgba_msaa, 128, 22, 102), [0, 252, 252, 255]); // 2D HUD quad on HDR
    assert_eq!(px_rgba(&rgba_msaa, 128, 4, 2), [0, 255, 0, 255]); // overlay on LDR
    let grabbed_rgba = read_rgba(&mut engine, ReadbackSource::GrabbedScene);
    assert_eq!(px_rgba(&grabbed_rgba, 128, 40, 40), [252, 0, 0, 255]);

    if eff > 1 {
        let intermediate_msaa = grabbed_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 0 && px[0] < 252)
            .count();
        assert!(
            intermediate_msaa > 0,
            "4x MSAA diagonal edge must produce intermediate anti-aliased pixels"
        );
    }

    // Switching back to 1x must preserve single-sample `scene_color` AND initialize `scene_depth` to 1.0!
    assert_eq!(engine.set_msaa_samples(1), 1);
    let preserved_after_switch = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        px_rgba(&preserved_after_switch, 128, 96, 96),
        [0, 0, 252, 255]
    );
    // Draw with Z-test `LessEqual` at z = 0.5 WITHOUT clearing depth first -> must pass because depth was cleared to 1.0!
    let mut zst = base_rhw_state(128, 128);
    zst.z_enable = true;
    zst.z_write_enable = true;
    zst.z_func = CompareFunc::LessEqual;
    engine
        .draw_3d(
            &zst,
            &rhw_quad_strip(84.0, 84.0, 108.0, 108.0, 0.5, [1.0, 1.0, 0.0, 1.0]),
            None,
        )
        .unwrap();
    let after_z = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        px_rgba(&after_z, 128, 96, 96),
        [252, 252, 0, 255],
        "fresh depth after set_msaa_samples must be 1.0 so z=0.5 passes LessEqual"
    );

    // Switching 1x -> 4x and submitting a partial LoadOp::Load draw WITHOUT clearing color must
    // preserve prior `scene_color` pixels symmetrically with 4x -> 1x!
    assert_eq!(engine.set_msaa_samples(4), eff);
    engine
        .draw_3d(
            &zst,
            &rhw_quad_strip(56.0, 56.0, 72.0, 72.0, 0.5, [1.0, 0.0, 1.0, 1.0]),
            None,
        )
        .unwrap();
    let after_up = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&after_up, 128, 64, 64), [252, 0, 252, 255]);
    assert_eq!(
        px_rgba(&after_up, 128, 96, 96),
        [252, 252, 0, 255],
        "1x -> 4x partial LoadOp::Load draw must preserve prior scene_color pixels"
    );

    // Exercise `present_2d` (`blit_scene_pipeline` under MSAA).
    let fb_2d = [12u8, 34, 56, 255].repeat(16);
    engine
        .present_2d(&fb_2d, 4, 4, 16, PixelFormat::Rgba8, None, None)
        .expect("present_2d under MSAA");
    let after_p2d = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&after_p2d, 128, 64, 64), [12, 34, 56, 255]);

    // Resize under MSAA must recreate MSAA color + depth cleanly and draw correctly at new size.
    engine.resize(160, 120);
    assert_eq!(engine.scene_size(), (160, 120));
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.2, 0.4, 0.6, 1.0], 1.0, None);
    let st_resized = base_rhw_state(160, 120);
    engine
        .draw_3d(
            &st_resized,
            &rhw_quad_strip(20.0, 20.0, 40.0, 40.0, 0.5, [1.0, 1.0, 1.0, 1.0]),
            None,
        )
        .unwrap();
    let after_resize = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&after_resize, 160, 30, 30), [252, 252, 252, 255]);
    let bg_res = px_rgba(&after_resize, 160, 140, 100);
    assert!(
        (50..=52).contains(&bg_res[0])
            && (101..=103).contains(&bg_res[1])
            && (152..=154).contains(&bg_res[2]),
        "midtone clear must stay within <= 1 LSB in ResolveLinear identity band: {bg_res:?}"
    );

    engine.suspend_surface();
    assert!(engine.texture_info(glass_tex).is_some());
    engine.destroy_texture(glass_tex);
}

#[test]
fn tbdr_msaa_discard_depth_promotion_and_post_present_reseed() {
    for req_msaa in [4u32, 1u32] {
        let mut engine = new_test_engine_msaa(128, 128, req_msaa);
        let eff = engine.msaa_samples();
        let has_msaa = u32::from(eff > 1);

        let glass_tex = engine
            .upload_texture(
                TextureId::INVALID,
                &[TextureMipLevel {
                    width: 64,
                    height: 64,
                    pitch: 64 * 4,
                    data: &vec![0u8; 64 * 64 * 4],
                }],
                TextureUploadDesc {
                    format: PixelFormat::Rgba8,
                    color_key: None,
                    palette: None,
                    generate_mipmaps: false,
                    color_space: TextureColorSpace::Linear,
                },
            )
            .unwrap();

        let mut zst = base_rhw_state(128, 128);
        zst.z_enable = true;
        zst.z_write_enable = true;
        zst.z_func = CompareFunc::LessEqual;

        // 1. Single-pass frame ending in `present()` discards MSAA color + depth while resolving `scene_color`.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(16.0, 16.0, 48.0, 48.0, 0.2, [1.0, 0.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        engine.present().unwrap();
        let st_present = engine.last_flush_stats();
        assert_eq!(st_present.scene_passes, 1);
        assert_eq!(st_present.depth_discards, 1);
        assert_eq!(st_present.msaa_color_discards, has_msaa);
        assert_eq!(st_present.promoted_depth_clears, 0);
        assert_eq!(st_present.msaa_seed_blits, 0);

        // `readback` calls empty `flush()` -> must preserve `last_flush_stats()` and return exact resolved pixels.
        let px1 = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(engine.last_flush_stats(), st_present);
        assert_eq!(px_rgba(&px1, 128, 32, 32), [252, 0, 0, 255]);
        assert_eq!(px_rgba(&px1, 128, 80, 80), [0, 0, 0, 255]);

        // 2. Partial `LoadOp::Load` draw AFTER `present()` (without ClearFull) + `capture_glass_refraction`
        // in the same flush must seed MSAA color via `identity_blit_bg` without clobbering `staging.blit_uniforms`,
        // preserve prior pixels at (32, 32), and pass `z = 0.5` because discarded depth upgraded to Clear(1.0).
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(60.0, 60.0, 84.0, 84.0, 0.5, [1.0, 1.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        assert!(engine.capture_glass_refraction(glass_tex));
        engine.flush();
        let st_reseed = engine.last_flush_stats();
        assert_eq!(st_reseed.scene_passes, 1);
        assert_eq!(st_reseed.msaa_seed_blits, has_msaa);
        assert_eq!(st_reseed.depth_discards, 0);
        let px2 = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(px_rgba(&px2, 128, 32, 32), [252, 0, 0, 255]);
        assert_eq!(px_rgba(&px2, 128, 72, 72), [252, 252, 0, 255]);

        // Also confirm a post-present partial draw followed in the same flush by `present_2d`
        // leaves `staging.blit_uniforms` intact and renders the exact 2D framebuffer color.
        engine.present().unwrap(); // empty flush, re-arm discard with a real present below:
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(8.0, 8.0, 24.0, 24.0, 0.5, [0.0, 0.0, 1.0, 1.0]),
                None,
            )
            .unwrap();
        engine.present().unwrap();
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(30.0, 30.0, 46.0, 46.0, 0.5, [1.0, 0.0, 1.0, 1.0]),
                None,
            )
            .unwrap();
        let fb_2d = [18u8, 52, 86, 255].repeat(16);
        engine
            .present_2d(&fb_2d, 4, 4, 16, PixelFormat::Rgba8, None, None)
            .unwrap();
        engine.present().unwrap();
        let st_reseed_p2d = engine.last_flush_stats();
        // `present_2d` executes on `LdrPass`, so only the post-present `draw_3d` runs a `ScenePass`.
        assert_eq!(st_reseed_p2d.scene_passes, 1);
        assert_eq!(st_reseed_p2d.msaa_seed_blits, has_msaa);
        let px_p2d = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(px_rgba(&px_p2d, 128, 64, 64), [18, 52, 86, 255]);

        // 3. Rain-style split pass: world (z = 0.2) -> CaptureGlassRefraction -> full-frame Clear(DEPTH, 1.0)
        // -> cab (z = 0.6) -> present(). Pass 2 promotes depth clear so BOTH passes discard depth!
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.2, [1.0, 0.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        assert!(engine.capture_glass_refraction(glass_tex));
        engine.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(40.0, 40.0, 88.0, 88.0, 0.6, [0.0, 1.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        engine.present().unwrap();
        let st_split = engine.last_flush_stats();
        assert_eq!(st_split.scene_passes, 2);
        assert_eq!(st_split.promoted_depth_clears, 1);
        assert_eq!(st_split.depth_discards, 2);
        assert_eq!(st_split.msaa_color_discards, has_msaa);
        assert_eq!(st_split.msaa_seed_blits, 0);
        let px_split = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(
            px_rgba(&px_split, 128, 64, 64),
            [0, 252, 0, 255],
            "cab quad at z=0.6 must pass depth test over world at z=0.2 after promoted depth clear"
        );
        assert_eq!(px_rgba(&px_split, 128, 16, 16), [252, 0, 0, 255]);

        // 4. ClearFull(COLOR) immediately followed by full-frame Clear(DEPTH) promotes to hardware depth clear.
        engine.clear(ClearFlags::COLOR, [0.0, 0.0, 1.0, 1.0], 1.0, None);
        engine.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(32.0, 32.0, 96.0, 96.0, 0.5, [1.0, 1.0, 1.0, 1.0]),
                None,
            )
            .unwrap();
        engine.present().unwrap();
        let st_col_dep = engine.last_flush_stats();
        assert_eq!(st_col_dep.scene_passes, 1);
        assert_eq!(st_col_dep.promoted_depth_clears, 1);
        assert_eq!(st_col_dep.depth_discards, 1);
        assert_eq!(st_col_dep.msaa_color_discards, has_msaa);
        let px_cd = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(px_rgba(&px_cd, 128, 64, 64), [252, 252, 252, 255]);
        assert_eq!(px_rgba(&px_cd, 128, 8, 8), [0, 0, 252, 255]);

        // 5. Frozen-backdrop frame-1 path: Pass 1 (world) -> SnapshotScene -> Pass 2 (ClearFull modal) -> present().
        // Allocate `grabbed_scene` once so Pass 1 + SnapshotScene + Pass 2 coalesce into a single flush;
        // Pass 1 must still resolve `scene_color` for `SnapshotScene` even while discarding MSAA color + depth!
        engine.snapshot_scene();
        engine.flush();
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.3, [0.0, 1.0, 1.0, 1.0]),
                None,
            )
            .unwrap();
        engine.snapshot_scene();
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(16.0, 16.0, 112.0, 112.0, 0.3, [1.0, 0.0, 1.0, 1.0]),
                None,
            )
            .unwrap();
        engine.present().unwrap();
        let st_snap = engine.last_flush_stats();
        assert_eq!(st_snap.scene_passes, 2);
        assert_eq!(st_snap.msaa_color_discards, 2 * has_msaa);
        assert_eq!(st_snap.depth_discards, 2);
        assert_eq!(st_snap.msaa_seed_blits, 0);
        let px_grab = read_rgba(&mut engine, ReadbackSource::GrabbedScene);
        assert_eq!(px_rgba(&px_grab, 128, 64, 64), [0, 252, 252, 255]);
        let px_modal = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(px_rgba(&px_modal, 128, 64, 64), [252, 0, 252, 255]);

        // 6. Partial sub-rect depth clear at the start of Pass 2 must NOT be promoted: depth outside
        // the sub-rect stays intact (z=0.2 occludes z=0.6), while inside the sub-rect z=0.6 passes.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.2, [1.0, 0.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        assert!(engine.capture_glass_refraction(glass_tex));
        engine.clear(
            ClearFlags::DEPTH,
            [0.0; 4],
            1.0,
            Some(ScissorRect {
                x: 64,
                y: 0,
                width: 64,
                height: 128,
            }),
        );
        engine
            .draw_3d(
                &zst,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.6, [0.0, 1.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        engine.present().unwrap();
        let st_sub = engine.last_flush_stats();
        assert_eq!(st_sub.scene_passes, 2);
        assert_eq!(st_sub.promoted_depth_clears, 0);
        assert_eq!(st_sub.depth_discards, 1);
        let px_sub = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(
            px_rgba(&px_sub, 128, 32, 64),
            [252, 0, 0, 255],
            "outside sub-rect depth clear must stay at z=0.2 and occlude green z=0.6"
        );
        assert_eq!(
            px_rgba(&px_sub, 128, 96, 64),
            [0, 252, 0, 255],
            "inside sub-rect depth clear must reset depth to 1.0 and let green z=0.6 pass"
        );

        engine.destroy_texture(glass_tex);
    }
}

#[test]
fn phase0_reversed_z_distant_separation_and_coplanar_decal_bias() {
    let run_once = |msaa: u32| -> Vec<u8> {
        let mut engine = new_test_engine_msaa(128, 128, msaa);
        // D3D7 perspective projection: near = 1.0, far = 2200.0, 90-deg FOV.
        let near = 1.0_f32;
        let far = 2200.0_f32;
        let q = far / (far - near);
        let mut proj = [0.0_f32; 16];
        proj[0] = 1.0;
        proj[5] = 1.0;
        proj[10] = q;
        proj[11] = 1.0;
        proj[14] = -q * near;

        let mut st = Draw3DState {
            is_rhw: false,
            has_diffuse: true,
            lighting_enable: false,
            z_enable: true,
            z_write_enable: true,
            z_func: CompareFunc::LessEqual,
            cull_mode: CullMode::None,
            primitive: PrimitiveType::TriangleList,
            proj_matrix: proj,
            pixel_viewport: PixelViewport::full(128, 128),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
            ..Default::default()
        };
        st.stages[0].color_op = 2; // SELECTARG1
        st.stages[0].color_arg1 = 0; // DIFFUSE

        let quad = |z: f32, half: f32, color: [f32; 4]| -> [Vertex3D; 6] {
            let rgba = rgba_u8(color);
            let v = |x: f32, y: f32| Vertex3D {
                pos: [x, y, z],
                color: rgba,
                ..Default::default()
            };
            [
                v(-half, -half),
                v(half, -half),
                v(half, half),
                v(-half, -half),
                v(half, half),
                v(-half, half),
            ]
        };

        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        // Draw nearer distant quad (990 m, green) BEFORE farther distant quad (992 m, red):
        // Reversed-Z Depth32Float must preserve separation and keep green on top.
        engine
            .draw_3d(&st, &quad(990.0, 800.0, [0.0, 1.0, 0.0, 1.0]), None)
            .unwrap();
        engine
            .draw_3d(&st, &quad(992.0, 800.0, [1.0, 0.0, 0.0, 1.0]), None)
            .unwrap();

        // Draw coplanar road decal (z = 990 m, blue, IS_DECAL + Z-test on, Z-write off -> positive Reversed-Z bias).
        let mut decal_st = st.clone();
        decal_st.z_write_enable = false;
        decal_st.semantic_material = SemanticMaterial {
            flags: SurfaceFlags::IS_DECAL,
            ..SemanticMaterial::default()
        };
        engine
            .draw_3d(&decal_st, &quad(990.0, 300.0, [0.0, 0.0, 1.0, 1.0]), None)
            .unwrap();

        engine.resolve_hdr_to_ldr();
        read_rgba(&mut engine, ReadbackSource::Scene)
    };

    for msaa in [1u32, 4] {
        let run_a = run_once(msaa);
        let run_b = run_once(msaa);
        assert_eq!(run_a, run_b, "msaa={msaa} readbacks must be byte-identical");
        // Center covered by coplanar blue decal at z=990 m
        assert_eq!(px_rgba(&run_a, 128, 64, 64), [0, 0, 252, 255]);
        // Outer ring covered by green z=990 m occluding red z=992 m
        assert_eq!(px_rgba(&run_a, 128, 24, 24), [0, 252, 0, 255]);
    }
}

#[test]
fn phase0_hdr_to_ldr_layering_refraction_clear_ldr_and_downsampled_readback() {
    let run_scene = |msaa: u32| -> (Vec<u8>, Vec<u8>) {
        let mut engine = new_test_engine_msaa(128, 128, msaa);
        let glass_init = vec![0u8; 64 * 64 * 4];
        let glass_tex = engine
            .upload_texture(
                TextureId::INVALID,
                &[TextureMipLevel {
                    width: 64,
                    height: 64,
                    pitch: 64 * 4,
                    data: &glass_init,
                }],
                TextureUploadDesc {
                    format: PixelFormat::Rgba8,
                    color_key: None,
                    palette: None,
                    generate_mipmaps: false,
                    color_space: TextureColorSpace::Linear,
                },
            )
            .unwrap();

        let quad_2d = |x0: f32, y0: f32, x1: f32, y1: f32, color: [f32; 4]| -> [Vertex2D; 6] {
            let rgba = rgba_u8(color);
            let v = |x: f32, y: f32| Vertex2D {
                pos: [x, y],
                color: rgba,
                ..Default::default()
            };
            [
                v(x0, y0),
                v(x1, y0),
                v(x1, y1),
                v(x0, y0),
                v(x1, y1),
                v(x0, y1),
            ]
        };
        let desc_2d = Draw2DBatchDesc {
            source: Quad2DSource::Solid,
            logical_width: 128,
            logical_height: 128,
            output_box: ScissorRect {
                x: 0,
                y: 0,
                width: 128,
                height: 128,
            },
            filter: FilterMode::Nearest,
            color_key: false,
            sharp_2d: false,
        };
        let mut rhw_st = Draw3DState {
            is_rhw: true,
            has_diffuse: true,
            z_enable: true,
            z_write_enable: true,
            z_func: CompareFunc::LessEqual,
            cull_mode: CullMode::None,
            primitive: PrimitiveType::TriangleStrip,
            pixel_viewport: PixelViewport::full(128, 128),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
            ..Default::default()
        };
        rhw_st.stages[0].color_op = 2;
        rhw_st.stages[0].color_arg1 = 0;

        // 1. World pass on scene_hdr (dark green background + cyan world quad).
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.5, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &rhw_st,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.8, [0.0, 0.6, 0.8, 1.0]),
                None,
            )
            .unwrap();
        // 2. HDR-safe glass refraction capture into Rgba8Unorm texture mid-frame.
        assert!(engine.capture_glass_refraction(glass_tex));
        // 3. In-world 2D mirror bezel while hdr_dirty == true -> lands on scene_hdr.
        engine.draw_2d_quads(
            &desc_2d,
            &quad_2d(16.0, 16.0, 80.0, 80.0, [1.0, 1.0, 0.0, 1.0]),
        );
        // 4. 3D cab pillar drawn after mirror bezel -> occludes right half of bezel on scene_hdr.
        engine
            .draw_3d(
                &rhw_st,
                &rhw_quad_strip(48.0, 0.0, 96.0, 128.0, 0.2, [0.8, 0.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        // 5. Explicit resolve_hdr_to_ldr() -> snapshot_scene() -> post-resolve 2D UI on scene_ldr.
        engine.resolve_hdr_to_ldr();
        engine.snapshot_scene();
        engine.draw_2d_quads(
            &desc_2d,
            &quad_2d(64.0, 64.0, 112.0, 112.0, [0.0, 0.0, 1.0, 1.0]),
        );
        engine.present().unwrap();

        let scene_px = read_rgba(&mut engine, ReadbackSource::Scene);
        let grab_px = read_rgba(&mut engine, ReadbackSource::GrabbedScene);

        // Verify `resolve_hdr_to_ldr()` + non-`present()` `flush()` (F6 screenshot path) still
        // triggers TBDR discard on transient HDR MSAA color & depth, `clear_ldr` starts a fresh
        // `LdrPass` in the same flush, and a duplicate `resolve_hdr_to_ldr()` when `!hdr_dirty`
        // is a no-op that preserves `scene_ldr`.
        let has_msaa = u32::from(engine.msaa_samples() > 1);
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [1.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.resolve_hdr_to_ldr();
        engine.flush();
        let st_f6 = engine.last_flush_stats();
        assert_eq!(st_f6.scene_passes, 1);
        assert_eq!(st_f6.depth_discards, 1);
        assert_eq!(st_f6.msaa_color_discards, has_msaa);

        engine.clear(ClearFlags::COLOR_AND_DEPTH, [1.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.resolve_hdr_to_ldr();
        engine.clear_ldr([0.0, 1.0, 0.0, 1.0]);
        engine.resolve_hdr_to_ldr(); // idempotent no-op: must NOT overwrite green with red HDR!
        engine.draw_2d_quads(
            &desc_2d,
            &quad_2d(0.0, 0.0, 32.0, 32.0, [1.0, 1.0, 1.0, 1.0]),
        );
        let loading_px = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(px_rgba(&loading_px, 128, 16, 16), [255, 255, 255, 255]);
        assert_eq!(
            px_rgba(&loading_px, 128, 96, 96),
            [0, 255, 0, 255],
            "clear_ldr after resolve_hdr_to_ldr in same flush must clear HDR and resist duplicate resolve"
        );

        // Verify unclamped HDR values (> 1.0) survive MSAA re-seed identically across 1x and 4x:
        // Clear HDR to 2.0 red, discard transient MSAA via resolve + flush, then alpha-blend 50%
        // black over it -> 2.0 * 0.5 = 1.0 (255), NOT 1.0 * 0.5 = 0.5 (128).
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [2.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.resolve_hdr_to_ldr();
        engine.flush();
        let mut blend_st = rhw_st.clone();
        blend_st.z_enable = false;
        blend_st.z_write_enable = false;
        blend_st.alpha_blend_enable = true;
        blend_st.src_blend = BlendFactor::SrcAlpha;
        blend_st.dst_blend = BlendFactor::InvSrcAlpha;
        engine
            .draw_3d(
                &blend_st,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.5, [0.0, 0.0, 0.0, 0.5]),
                None,
            )
            .unwrap();
        engine.resolve_hdr_to_ldr();
        let hdr_reseed_px = read_rgba(&mut engine, ReadbackSource::Scene);
        // R = 2.0 * 0.5 = 1.0 linear -> 252 sRGB via ResolveLinear (clamped 1.0 * 0.5 would be ~188),
        // A = 0.5 + 1.0 * 0.5 = 1.0 (255) via Porter-Duff Over alpha accumulation.
        assert_eq!(
            px_rgba(&hdr_reseed_px, 128, 64, 64),
            [252, 0, 0, 255],
            "MSAA seed pass must preserve HDR values > 1.0 without clamping before blending"
        );

        // Verify mid-frame readback_downsampled(Scene) auto-resolves with discard_hdr = false,
        // preserving scene_depth for a subsequent depth-tested 3D draw!
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(
                &rhw_st,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.3, [0.0, 1.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        let mut thumb = vec![0u8; 32 * 32 * 4];
        engine
            .readback_downsampled(
                ReadbackSource::Scene,
                None,
                &mut thumb,
                32,
                32,
                32 * 4,
                ReadbackFormat::Rgba8,
            )
            .unwrap();
        assert_eq!(px_rgba(&thumb, 32, 16, 16), [0, 252, 0, 255]);
        // Now draw farther quad (z = 0.7 > 0.3): must be occluded by preserved depth = 0.3!
        engine
            .draw_3d(
                &rhw_st,
                &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.7, [1.0, 0.0, 0.0, 1.0]),
                None,
            )
            .unwrap();
        let after_ds = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(
            px_rgba(&after_ds, 128, 64, 64),
            [0, 252, 0, 255],
            "mid-frame readback_downsampled(Scene) must preserve scene_depth for subsequent 3D draws"
        );

        // Verify glass_tex received non-black refracted world capture without format errors.
        let mut draw_glass = desc_2d;
        draw_glass.source = Quad2DSource::Texture(glass_tex);
        engine.clear_ldr([0.0, 0.0, 0.0, 1.0]);
        engine.draw_2d_quads(&draw_glass, &quad_2d(0.0, 0.0, 128.0, 128.0, [1.0; 4]));
        let glass_px = read_rgba(&mut engine, ReadbackSource::Scene);
        let gcenter = px_rgba(&glass_px, 128, 64, 64);
        assert!(
            gcenter[1] > 100 && gcenter[2] > 120,
            "glass refraction must capture cyan world from Rgba16Float scene_hdr, got {gcenter:?}"
        );

        engine.destroy_texture(glass_tex);
        (scene_px, grab_px)
    };

    for msaa in [1u32, 4] {
        let (scene_a, grab_a) = run_scene(msaa);
        let (scene_b, grab_b) = run_scene(msaa);
        assert_eq!(scene_a, scene_b, "msaa={msaa} scene must be deterministic");
        assert_eq!(grab_a, grab_b, "msaa={msaa} grab must be deterministic");

        // Left part of mirror bezel (x=24, y=32): visible yellow on HDR (ResolveLinear 252).
        assert_eq!(px_rgba(&scene_a, 128, 24, 32), [252, 252, 0, 255]);
        // Right part of mirror bezel (x=64, y=32): occluded by 3D red cab (`0.8` sRGB in identity band -> 204)!
        let cab_px = px_rgba(&scene_a, 128, 64, 32);
        assert!(
            (203..=205).contains(&cab_px[0]) && cab_px[1] == 0 && cab_px[2] == 0,
            "cab pixel: {cab_px:?}"
        );
        // Post-resolve blue UI quad (x=80, y=80): rendered ON TOP of red cab on scene_ldr (exact 255)!
        assert_eq!(px_rgba(&scene_a, 128, 80, 80), [0, 0, 255, 255]);
        // GrabbedScene captured BEFORE post-resolve blue UI -> still shows red cab at (80, 80)!
        let grab_cab = px_rgba(&grab_a, 128, 80, 80);
        assert!(
            (203..=205).contains(&grab_cab[0]) && grab_cab[1] == 0 && grab_cab[2] == 0,
            "grabbed cab pixel: {grab_cab:?}"
        );
    }
}

#[test]
fn decoupled_render_scale_resizes_hdr_targets_and_scales_cleanly_to_native_ldr() {
    let quad_2d = |x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]| -> [Vertex2D; 6] {
        let rgba = rgba_u8(col);
        let v = |x: f32, y: f32, u: f32, w: f32| Vertex2D {
            pos: [x, y],
            uv: [u, w],
            color: rgba,
            uv_clamp: [0.0, 0.0, 1.0, 1.0],
        };
        [
            v(x0, y0, 0.0, 0.0),
            v(x1, y0, 1.0, 0.0),
            v(x1, y1, 1.0, 1.0),
            v(x0, y0, 0.0, 0.0),
            v(x1, y1, 1.0, 1.0),
            v(x0, y1, 0.0, 1.0),
        ]
    };

    let mut engine = new_test_engine(320, 240);
    assert_eq!(engine.scene_size(), (320, 240));
    assert_eq!(engine.hdr_size(), (320, 240));
    assert_eq!(engine.render_scale(), 1.0);
    assert_eq!(engine.active_2d_target_size(), (320, 240));

    // Out-of-range & non-finite scale clamping.
    assert_eq!(engine.set_render_scale(f32::NAN), 1.0);
    assert_eq!(engine.set_render_scale(0.10), 0.50);
    assert_eq!(engine.hdr_size(), (160, 120));
    assert_eq!(engine.scene_size(), (320, 240));
    // set_render_scale must leave hdr_dirty == false so post-reset active_2d_target_size is native.
    assert_eq!(engine.active_2d_target_size(), (320, 240));

    // Upload a solid green texture before scale switches to ensure resources remain valid.
    let green_rgba = [0u8, 255, 0, 255];
    let tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 1,
                height: 1,
                pitch: 4,
                data: &green_rgba,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();

    // Test 0.50x (160x120), 1.50x (480x360), and 1.00x (320x240) including MSAA toggle at != 1.0.
    for &(scale, exp_hdr) in &[
        (0.50f32, (160u32, 120u32)),
        (1.50, (480, 360)),
        (1.00, (320, 240)),
    ] {
        assert_eq!(engine.set_render_scale(scale), scale);
        assert_eq!(engine.hdr_size(), exp_hdr);
        assert_eq!(engine.scene_size(), (320, 240));
        assert_eq!(engine.active_2d_target_size(), (320, 240));

        // Toggle MSAA 4x -> 1x at non-1.0 render_scale to verify HDR MSAA/depth use hdr_size().
        let eff_msaa = engine.set_msaa_samples(4);
        assert!(eff_msaa >= 1);

        // 1. Clear HDR to blue and draw a red 3D quad covering the left half of HDR.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 1.0, 1.0], 1.0, None);
        assert_eq!(engine.active_2d_target_size(), exp_hdr);

        let (hw, hh) = exp_hdr;
        let rhw_st = base_rhw_state(hw, hh);
        engine
            .draw_3d(
                &rhw_st,
                &rhw_quad_strip(
                    0.0,
                    0.0,
                    (hw / 2) as f32,
                    hh as f32,
                    0.5,
                    [1.0, 0.0, 0.0, 1.0],
                ),
                None,
            )
            .unwrap();

        // 2. Draw an in-world 2D textured quad on the bottom-right quadrant of HDR.
        let in_world_desc = Draw2DBatchDesc {
            source: Quad2DSource::Texture(tex),
            logical_width: hw,
            logical_height: hh,
            output_box: ScissorRect {
                x: 0,
                y: 0,
                width: hw,
                height: hh,
            },
            filter: FilterMode::Nearest,
            color_key: false,
            sharp_2d: false,
        };
        engine.draw_2d_quads(
            &in_world_desc,
            &quad_2d(
                (hw / 2) as f32,
                (hh / 2) as f32,
                hw as f32,
                hh as f32,
                [1.0; 4],
            ),
        );

        // 3. Resolve HDR -> native LDR (320x240) and draw a yellow post-resolve UI quad on top-right.
        engine.resolve_hdr_to_ldr();
        assert_eq!(engine.active_2d_target_size(), (320, 240));

        let ui_desc = Draw2DBatchDesc {
            source: Quad2DSource::Solid,
            logical_width: 320,
            logical_height: 240,
            output_box: ScissorRect {
                x: 0,
                y: 0,
                width: 320,
                height: 240,
            },
            filter: FilterMode::Nearest,
            color_key: false,
            sharp_2d: false,
        };
        engine.draw_2d_quads(
            &ui_desc,
            &quad_2d(240.0, 0.0, 320.0, 80.0, [1.0, 1.0, 0.0, 1.0]),
        );

        let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(rgba.len(), 320 * 240 * 4);
        // Left half: scaled red 3D quad (ResolveLinear 252).
        assert_eq!(px_rgba(&rgba, 320, 80, 120), [252, 0, 0, 255]);
        // Top-right corner: crisp yellow native LDR UI quad (exact 255).
        assert_eq!(px_rgba(&rgba, 320, 280, 40), [255, 255, 0, 255]);
        // Mid-right (above bottom-right quad, outside yellow UI): scaled blue HDR clear (252).
        assert_eq!(px_rgba(&rgba, 320, 200, 40), [0, 0, 252, 255]);
        // Bottom-right quadrant: scaled green textured in-world 2D quad (252).
        assert_eq!(px_rgba(&rgba, 320, 240, 180), [0, 252, 0, 255]);

        // 4. Verify UiRenderer::submit with clear_black=true while hdr_dirty=true sizes to native LDR.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.2, 0.2, 0.2, 1.0], 1.0, None);
        assert_eq!(engine.active_2d_target_size(), exp_hdr);
        let mut ui_renderer = openkor_render::UiRenderer::new(&mut engine).unwrap();
        let mut dl = openkor_ui::UiDrawList::new(
            openkor_ui::LogicalCanvas::FullViewport {
                width: 320.0,
                height: 240.0,
            },
            true,
        );
        dl.rect(
            openkor_ui::UiRect::new(260.0, 180.0, 40.0, 40.0),
            openkor_ui::UiColor::rgba(255, 0, 255, 255),
        );
        ui_renderer.submit(&mut engine, &dl);
        assert_eq!(engine.active_2d_target_size(), (320, 240));
        let ui_px = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(px_rgba(&ui_px, 320, 280, 200), [255, 0, 255, 255]);
        assert_eq!(px_rgba(&ui_px, 320, 10, 10), [0, 0, 0, 255]);

        // 5. Verify `overlay_draw_triangles` renders into native LDR (never HDR viewport) at every scale.
        engine.overlay_upload_atlas_r8(1, 1, &[255]).unwrap();
        let cyan = u32::from_le_bytes([0, 255, 255, 255]);
        let overlay_quad = [
            OverlayVertex {
                x: 16.0,
                y: 16.0,
                u: 0.0,
                v: 0.0,
                rgba: cyan,
            },
            OverlayVertex {
                x: 64.0,
                y: 16.0,
                u: 1.0,
                v: 0.0,
                rgba: cyan,
            },
            OverlayVertex {
                x: 64.0,
                y: 64.0,
                u: 1.0,
                v: 1.0,
                rgba: cyan,
            },
            OverlayVertex {
                x: 16.0,
                y: 16.0,
                u: 0.0,
                v: 0.0,
                rgba: cyan,
            },
            OverlayVertex {
                x: 64.0,
                y: 64.0,
                u: 1.0,
                v: 1.0,
                rgba: cyan,
            },
            OverlayVertex {
                x: 16.0,
                y: 64.0,
                u: 0.0,
                v: 1.0,
                rgba: cyan,
            },
        ];
        engine.overlay_draw_triangles(&overlay_quad, 320, 240, None);
        let ov_px = read_rgba(&mut engine, ReadbackSource::Scene);
        assert_eq!(px_rgba(&ov_px, 320, 40, 40), [0, 255, 255, 255]);
        assert_eq!(px_rgba(&ov_px, 320, 10, 10), [0, 0, 0, 255]);

        let _ = engine.set_msaa_samples(1);
    }

    // Clamp upper bound as well.
    assert_eq!(engine.set_render_scale(3.0), 1.50);
    assert_eq!(engine.hdr_size(), (480, 360));
    engine.destroy_texture(tex);
}

#[test]
fn phase2_resolve_linear_fidelity_hdr_rolloff_decal_scope_a2c_and_glass_srgb_parity() {
    // 1. ResolveLinear [0, 0.95] linear (0..249/255 sRGB) fidelity <= 2 LSB + HDR > 1.0 rolloff.
    {
        let mut engine = new_test_engine(64, 64);
        for &srgb_u8 in &[0u8, 32, 64, 128, 192, 224, 248] {
            let f = f32::from(srgb_u8) / 255.0;
            engine.clear(ClearFlags::COLOR, [f, f, f, 1.0], 1.0, None);
            let p = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 64, 32, 32);
            assert!(
                p[0].abs_diff(srgb_u8) <= 2
                    && p[1].abs_diff(srgb_u8) <= 2
                    && p[2].abs_diff(srgb_u8) <= 2,
                "ResolveLinear identity band must preserve sRGB {srgb_u8} within <=2 LSB, got {p:?}"
            );
        }
        // HDR rolloff: 1.0 -> 0.975 linear (~252), 4.0 -> 0.999 linear (~255), strictly monotonic.
        engine.clear(ClearFlags::COLOR, [1.0, 0.0, 0.0, 1.0], 1.0, None);
        let p_1 = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 64, 32, 32)[0];
        engine.clear(ClearFlags::COLOR, [2.0, 0.0, 0.0, 1.0], 1.0, None);
        let p_2 = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 64, 32, 32)[0];
        engine.clear(ClearFlags::COLOR, [8.0, 0.0, 0.0, 1.0], 1.0, None);
        let p_8 = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 64, 32, 32)[0];
        assert_eq!(p_1, 252);
        assert!(
            p_2 > p_1 && p_8 >= p_2,
            "HDR shoulder must compress monotonically: p1={p_1}, p2={p_2}, p8={p_8}"
        );
    }

    // 2. IS_DECAL-scoped depth bias: non-decal z_write_enable=false must NOT get pushed ahead
    //    of an opaque surface at coplanar depth under strict `Less`, whereas IS_DECAL wins.
    {
        let mut engine = new_test_engine(64, 64);
        let mut st = Draw3DState {
            primitive: PrimitiveType::TriangleStrip,
            is_rhw: false,
            has_diffuse: true,
            pixel_viewport: PixelViewport::full(64, 64),
            cull_mode: CullMode::None,
            z_enable: true,
            z_write_enable: true,
            z_func: CompareFunc::Less,
            ..Default::default()
        };
        st.stages[0].color_op = 2; // SELECTARG1
        st.stages[0].color_arg1 = 0; // DIFFUSE
        let quad3d = |col: [u8; 4]| {
            [
                Vertex3D {
                    pos: [-1.0, -1.0, 0.5],
                    color: col,
                    ..Default::default()
                },
                Vertex3D {
                    pos: [1.0, -1.0, 0.5],
                    color: col,
                    ..Default::default()
                },
                Vertex3D {
                    pos: [-1.0, 1.0, 0.5],
                    color: col,
                    ..Default::default()
                },
                Vertex3D {
                    pos: [1.0, 1.0, 0.5],
                    color: col,
                    ..Default::default()
                },
            ]
        };
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine
            .draw_3d(&st, &quad3d([0, 255, 0, 255]), None)
            .unwrap();

        // Coplanar non-decal with `CompareFunc::Less` and `z_write_enable = false` -> NO bias -> fails Less!
        let mut non_decal = st.clone();
        non_decal.z_write_enable = false;
        non_decal.semantic_material = SemanticMaterial::default();
        engine
            .draw_3d(&non_decal, &quad3d([255, 0, 0, 255]), None)
            .unwrap();
        let after_non_decal = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 64, 32, 32);
        assert_eq!(
            after_non_decal,
            [0, 252, 0, 255],
            "non-decal must not receive coplanar depth bias under Less"
        );

        // Coplanar `IS_DECAL` with `CompareFunc::Less` and `z_write_enable = false` -> biased -> passes Less!
        let mut decal = non_decal;
        decal.semantic_material.flags = SurfaceFlags::IS_DECAL;
        engine
            .draw_3d(&decal, &quad3d([0, 0, 255, 255]), None)
            .unwrap();
        let after_decal = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 64, 32, 32);
        assert_eq!(
            after_decal,
            [0, 0, 252, 255],
            "IS_DECAL must receive positive Reversed-Z depth bias and win coplanar Less test"
        );
    }

    // 3. 1x vs 4x MSAA alpha_to_coverage + byte-identical determinism.
    {
        let mut grad = vec![0u8; 16 * 16 * 4];
        for y in 0..16 {
            for x in 0..16 {
                let a = (x * 17).min(255) as u8;
                let off = (y * 16 + x) * 4;
                grad[off..off + 4].copy_from_slice(&[255, 255, 255, a]);
            }
        }
        let run_a2c = |msaa: u32| -> (u32, Vec<u8>) {
            let mut engine = new_test_engine_msaa(64, 64, msaa);
            let eff = engine.msaa_samples();
            let tex = engine
                .upload_texture(
                    TextureId::INVALID,
                    &[TextureMipLevel {
                        width: 16,
                        height: 16,
                        pitch: 64,
                        data: &grad,
                    }],
                    TextureUploadDesc {
                        format: PixelFormat::Rgba8,
                        color_key: None,
                        palette: None,
                        generate_mipmaps: false,
                        color_space: TextureColorSpace::Srgb,
                    },
                )
                .unwrap();
            engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            let mut st = Draw3DState {
                primitive: PrimitiveType::TriangleStrip,
                is_rhw: false,
                has_diffuse: true,
                pixel_viewport: PixelViewport::full(64, 64),
                cull_mode: CullMode::None,
                z_enable: false,
                z_write_enable: false,
                ..Default::default()
            };
            st.stages[0].texture = tex;
            st.stages[0].color_op = 2; // SELECTARG1
            st.stages[0].color_arg1 = 2; // TEXTURE
            st.stages[0].alpha_op = 2;
            st.stages[0].alpha_arg1 = 2;
            st.stages[0].mag_filter = FilterMode::Linear;
            st.stages[0].min_filter = FilterMode::Linear;
            st.alpha_test_enable = true;
            st.alpha_func = CompareFunc::GreaterEqual;
            st.alpha_ref = 128;
            st.alpha_to_coverage = true;
            let quad3d = [
                Vertex3D {
                    pos: [-1.0, -1.0, 0.5],
                    uv0: [0.0, 0.0],
                    ..Default::default()
                },
                Vertex3D {
                    pos: [1.0, -1.0, 0.5],
                    uv0: [1.0, 0.0],
                    ..Default::default()
                },
                Vertex3D {
                    pos: [-1.0, 1.0, 0.5],
                    uv0: [0.0, 1.0],
                    ..Default::default()
                },
                Vertex3D {
                    pos: [1.0, 1.0, 0.5],
                    uv0: [1.0, 1.0],
                    ..Default::default()
                },
            ];
            engine.draw_3d(&st, &quad3d, None).unwrap();
            let px = read_rgba(&mut engine, ReadbackSource::Scene);
            engine.destroy_texture(tex);
            (eff, px)
        };
        let (_, img1_a) = run_a2c(1);
        let (_, img1_b) = run_a2c(1);
        assert_eq!(
            img1_a, img1_b,
            "1x alpha_to_coverage fallback must be byte-identical"
        );
        // Left side (alpha < 0.5) discarded, right side (alpha > 0.5) solid white RGB.
        assert_eq!(px_rgba(&img1_a, 64, 8, 32), [0, 0, 0, 255]);
        assert_eq!(&px_rgba(&img1_a, 64, 56, 32)[..3], &[252, 252, 252]);

        let (eff4, img4_a) = run_a2c(4);
        let (_, img4_b) = run_a2c(4);
        assert_eq!(
            img4_a, img4_b,
            "4x alpha_to_coverage must be byte-identical"
        );
        assert_eq!(px_rgba(&img4_a, 64, 8, 32), [0, 0, 0, 255]);
        assert_eq!(&px_rgba(&img4_a, 64, 56, 32)[..3], &[252, 252, 252]);
        if eff4 > 1 {
            let seam_mid = img4_a
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[0] > 0 && p[0] < 252)
                .count();
            assert!(
                seam_mid > 0,
                "4x MSAA alpha_to_coverage must emit intermediate coverage pixels along alpha seam"
            );

            // Regression check: `alpha_to_coverage = true` combined with `alpha_test_enable = true`
            // and `alpha_ref = 0` MUST emit 0% coverage on fully transparent (`cur.a == 0`) pixels,
            // never 50% ghost coverage.
            let mut engine0 = new_test_engine_msaa(64, 64, 4);
            let zero_alpha_pixels = [255u8, 255, 255, 0].repeat(4);
            let tex0 = engine0
                .upload_texture(
                    TextureId::INVALID,
                    &[TextureMipLevel {
                        width: 2,
                        height: 2,
                        pitch: 8,
                        data: &zero_alpha_pixels,
                    }],
                    TextureUploadDesc {
                        format: PixelFormat::Rgba8,
                        color_key: None,
                        palette: None,
                        generate_mipmaps: false,
                        color_space: TextureColorSpace::Srgb,
                    },
                )
                .unwrap();
            engine0.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            let mut st0 = Draw3DState {
                primitive: PrimitiveType::TriangleStrip,
                is_rhw: false,
                has_diffuse: true,
                pixel_viewport: PixelViewport::full(64, 64),
                cull_mode: CullMode::None,
                z_enable: false,
                z_write_enable: false,
                alpha_test_enable: true,
                alpha_func: CompareFunc::Greater,
                alpha_ref: 0,
                alpha_to_coverage: true,
                ..Default::default()
            };
            st0.stages[0].texture = tex0;
            st0.stages[0].color_op = 2;
            st0.stages[0].color_arg1 = 2;
            st0.stages[0].alpha_op = 2;
            st0.stages[0].alpha_arg1 = 2;
            let quad3d = [
                Vertex3D {
                    pos: [-1.0, -1.0, 0.5],
                    uv0: [0.0, 0.0],
                    ..Default::default()
                },
                Vertex3D {
                    pos: [1.0, -1.0, 0.5],
                    uv0: [1.0, 0.0],
                    ..Default::default()
                },
                Vertex3D {
                    pos: [-1.0, 1.0, 0.5],
                    uv0: [0.0, 1.0],
                    ..Default::default()
                },
                Vertex3D {
                    pos: [1.0, 1.0, 0.5],
                    uv0: [1.0, 1.0],
                    ..Default::default()
                },
            ];
            engine0.draw_3d(&st0, &quad3d, None).unwrap();
            let px0 = read_rgba(&mut engine0, ReadbackSource::Scene);
            assert_eq!(
                px_rgba(&px0, 64, 32, 32),
                [0, 0, 0, 255],
                "A2C with alpha_ref=0 must emit 0% coverage on alpha==0 pixels"
            );
            engine0.destroy_texture(tex0);
        }
    }

    // 4. capture_glass_refraction parity on both Linear (Rgba8Unorm) and Srgb (Rgba8UnormSrgb) targets.
    {
        let mut engine = new_test_engine(64, 64);
        let zero = vec![0u8; 32 * 32 * 4];
        let tex_unorm = engine
            .upload_texture(
                TextureId::INVALID,
                &[TextureMipLevel {
                    width: 32,
                    height: 32,
                    pitch: 128,
                    data: &zero,
                }],
                TextureUploadDesc {
                    format: PixelFormat::Rgba8,
                    color_key: None,
                    palette: None,
                    generate_mipmaps: false,
                    color_space: TextureColorSpace::Linear,
                },
            )
            .unwrap();
        let tex_srgb = engine
            .upload_texture(
                TextureId::INVALID,
                &[TextureMipLevel {
                    width: 32,
                    height: 32,
                    pitch: 128,
                    data: &zero,
                }],
                TextureUploadDesc {
                    format: PixelFormat::Rgba8,
                    color_key: None,
                    palette: None,
                    generate_mipmaps: false,
                    color_space: TextureColorSpace::Srgb,
                },
            )
            .unwrap();

        engine.clear(ClearFlags::COLOR, [0.5, 0.5, 0.5, 1.0], 1.0, None);
        assert!(engine.capture_glass_refraction(tex_unorm));
        assert!(engine.capture_glass_refraction(tex_srgb));

        let q2d = [
            Vertex2D {
                pos: [0.0, 0.0],
                uv: [0.0, 0.0],
                ..Default::default()
            },
            Vertex2D {
                pos: [64.0, 0.0],
                uv: [1.0, 0.0],
                ..Default::default()
            },
            Vertex2D {
                pos: [64.0, 64.0],
                uv: [1.0, 1.0],
                ..Default::default()
            },
            Vertex2D {
                pos: [0.0, 0.0],
                uv: [0.0, 0.0],
                ..Default::default()
            },
            Vertex2D {
                pos: [64.0, 64.0],
                uv: [1.0, 1.0],
                ..Default::default()
            },
            Vertex2D {
                pos: [0.0, 64.0],
                uv: [0.0, 1.0],
                ..Default::default()
            },
        ];
        let mut draw_tex = |tid: TextureId| -> [u8; 4] {
            engine.clear_ldr([0.0, 0.0, 0.0, 1.0]);
            engine.draw_2d_quads(
                &Draw2DBatchDesc {
                    source: Quad2DSource::Texture(tid),
                    filter: FilterMode::Nearest,
                    color_key: false,
                    sharp_2d: false,
                    output_box: ScissorRect {
                        x: 0,
                        y: 0,
                        width: 64,
                        height: 64,
                    },
                    logical_width: 64,
                    logical_height: 64,
                },
                &q2d,
            );
            px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 64, 32, 32)
        };
        let p_unorm = draw_tex(tex_unorm);
        let p_srgb = draw_tex(tex_srgb);
        assert!(
            p_unorm[0].abs_diff(p_srgb[0]) <= 2
                && p_unorm[1].abs_diff(p_srgb[1]) <= 2
                && p_unorm[2].abs_diff(p_srgb[2]) <= 2
                && p_srgb[0] > 80,
            "capture_glass_refraction must produce matching sRGB output on Rgba8Unorm ({p_unorm:?}) and Rgba8UnormSrgb ({p_srgb:?})"
        );
        engine.destroy_texture(tex_unorm);
        engine.destroy_texture(tex_srgb);
    }

    // 5. Compact vertex byte strides contract.
    assert_eq!(openkor_render::shaders::VERTEX_3D_STRIDE, 36);
    assert_eq!(openkor_render::shaders::VERTEX_2D_STRIDE, 28);
}

#[test]
fn phase2_frame_pipeline_warmup_and_pass_profiler_multi_flush_safety() {
    let mut engine = new_test_engine_msaa(128, 128, 1);

    // 1. Core PSO warmup populates cached 3D pipelines idempotently at 1x and 4x MSAA.
    assert_eq!(engine.cached_scene_pipeline_count(), 0);
    let warmed_1x = engine.warmup_core_pipelines();
    assert!(
        warmed_1x >= 16,
        "1x warmup must pre-compile core opaque/decal/translucent/sky PSOs, got {warmed_1x}"
    );
    assert_eq!(engine.warmup_core_pipelines(), warmed_1x);

    let eff_msaa = engine.set_msaa_samples(4);
    assert_eq!(engine.cached_scene_pipeline_count(), 0);
    let warmed_msaa = engine.warmup_core_pipelines();
    if eff_msaa > 1 {
        assert!(
            warmed_msaa > warmed_1x,
            "MSAA warmup must additionally compile alpha_to_coverage PSOs ({warmed_msaa} vs {warmed_1x})"
        );
    } else {
        assert_eq!(warmed_msaa, warmed_1x);
    }

    // 2. Multi-flush PassProfiler ring stress: 6 flushes inside one frame (> 3 ring slots!)
    //    across 5 frames must never panic ("Buffer is still mapped") and must stay <= MAX_PROFILED_PASSES.
    let st = base_rhw_state(128, 128);
    let mut saw_gpu_sample = false;
    for frame in 0..5u32 {
        for sub in 0..6u32 {
            let col = if sub % 2 == 0 {
                [0.8, 0.2, 0.1, 1.0]
            } else {
                [0.1, 0.6, 0.9, 1.0]
            };
            engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            engine
                .draw_3d(&st, &rhw_quad_strip(0.0, 0.0, 128.0, 128.0, 0.5, col), None)
                .unwrap();
            engine.flush();
        }
        engine.present().unwrap();

        let timings = engine.last_pass_timings();
        assert!(
            !timings.is_empty() && timings.len() <= openkor_render::MAX_PROFILED_PASSES,
            "frame {frame} timings must be non-empty and bounded: len={}",
            timings.len()
        );
        for sample in timings {
            assert!(!sample.label.is_empty());
            assert!(sample.cpu_ms.is_finite() && sample.cpu_ms >= 0.0);
            if let Some(gpu_ms) = sample.gpu_ms {
                assert!(engine.gpu_timestamps_enabled());
                assert!(gpu_ms.is_finite() && gpu_ms >= 0.0);
                saw_gpu_sample = true;
            }
        }
    }

    // 3. Target lifecycle under FrameTargets: resize + render_scale preserves valid profiler & readback.
    engine.set_render_scale(0.75);
    engine.resize(160, 120);
    assert_eq!(engine.scene_size(), (160, 120));
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.2, 0.5, 0.8, 1.0], 1.0, None);
    engine.present().unwrap();
    let p = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 160, 80, 60);
    assert!(
        p[0].abs_diff(51) <= 2 && p[1].abs_diff(128) <= 2 && p[2].abs_diff(204) <= 2,
        "resized FrameTargets readback: {p:?}"
    );
    let _ = saw_gpu_sample;
}

#[test]
fn phase3_clustered_16_lights_mirror_overhang_mid_flush_and_single_scene_pass() {
    let mut engine = new_test_engine(160, 120);

    let view_mat = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    // D3D7 perspective matrix mapping view_z in [1, 100] -> ndc_z in [0, 1]
    let near_z = 1.0_f32;
    let far_z = 100.0_f32;
    let q = far_z / (far_z - near_z);
    let proj_mat = [
        1.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0, //
    ];

    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleStrip,
        is_rhw: false,
        has_normal: true,
        pixel_viewport: PixelViewport::full(160, 120),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        z_enable: false,
        lighting_enable: true,
        color_vertex: false,
        global_ambient: [0.0, 0.0, 0.0, 1.0],
        material: MaterialDesc::default(),
        ..Default::default()
    };
    st.stages[0].color_op = 2; // SELECTARG1
    st.stages[0].color_arg1 = 0; // DIFFUSE
    st.stages[1].color_op = 1; // DISABLE

    let n = [0.0, 0.0, -1.0];
    let wall = [
        Vertex3D {
            pos: [-10.0, -10.0, 10.0],
            normal: n,
            ..Default::default()
        },
        Vertex3D {
            pos: [10.0, -10.0, 10.0],
            normal: n,
            ..Default::default()
        },
        Vertex3D {
            pos: [-10.0, 10.0, 10.0],
            normal: n,
            ..Default::default()
        },
        Vertex3D {
            pos: [10.0, 10.0, 10.0],
            normal: n,
            ..Default::default()
        },
    ];

    // 1. 16 simultaneous local point lights (> 8 Classic cap!): 8 red on left half, 8 blue on right half.
    let mut local_16 = Vec::new();
    for i in 0..16usize {
        let is_left = i < 8;
        let x = if is_left { -5.0 } else { 5.0 };
        let y = ((i % 8) as f32 - 3.5) * 0.4;
        local_16.push(LightDesc {
            kind: LightType::Point,
            position: [x, y, 8.5],
            direction: [0.0, 0.0, 1.0],
            diffuse: if is_left {
                [0.25, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 0.25, 1.0]
            },
            ambient: [0.0; 4],
            attenuation: [1.0, 0.0, 0.0],
            range: 4.0,
            falloff: 1.0,
            theta: 0.0,
            phi: 0.0,
            grazing_lift: 0.0,
            ..LightDesc::default()
        });
    }

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(160, 120),
        near_z,
        far_z,
        sky_ambient: [0.0, 0.0, 0.0, 1.0],
        ground_ambient: [0.0, 0.0, 0.0, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &local_16,
    });
    engine.draw_3d(&st, &wall, None).unwrap();
    // Force a mid-frame flush while the clustered view is still active, then draw right-half again!
    engine.flush();
    assert!(
        engine
            .last_pass_timings()
            .iter()
            .any(|s| s.label == "LightCull"),
        "PassProfiler must record LightCull compute pass: {:?}",
        engine.last_pass_timings()
    );
    // Draw a second strip covering the full wall AFTER the forced mid-frame flush to prove recovery!
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&st, &wall, None).unwrap();
    engine.end_clustered_view();

    let rgba = read_rgba(&mut engine, ReadbackSource::Scene);
    let left_px = px_rgba(&rgba, 160, 40, 60);
    let right_px = px_rgba(&rgba, 160, 120, 60);
    assert!(
        left_px[0] > 110 && left_px[2] < 5,
        "left cluster must sum all 8 red lights cleanly after mid-frame flush: {left_px:?}"
    );
    assert!(
        right_px[2] > 110 && right_px[0] < 5,
        "right cluster must sum all 8 blue lights cleanly (>8 total lights): {right_px:?}"
    );

    // 2. Negative-X mirror projection + overhanging viewport (`x = -20, width = 100`)
    //    AND multi-view single-flush TBDR check (`scene_passes == 1`).
    let mut mirror_proj = proj_mat;
    mirror_proj[0] = -1.0; // negative-X mirror parity
    let overhang_vp = PixelViewport {
        x: -20,
        y: 0,
        width: 100,
        height: 120,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    // Single bright green light at world X = +4.0 -> under negative-X mirror proj, lands at ndc_x = -0.4
    // which in viewport [-20..80] maps to x = -20 + 0.3 * 100 = 10 px (inside clamped [0..80])!
    let mirror_light = [LightDesc {
        kind: LightType::Point,
        position: [4.0, 0.0, 8.5],
        direction: [0.0, 0.0, 1.0],
        diffuse: [0.0, 1.0, 0.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 4.5,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    }];

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    // View 1: main clustered view
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(160, 120),
        near_z,
        far_z,
        sky_ambient: [0.0, 0.0, 0.0, 1.0],
        ground_ambient: [0.0, 0.0, 0.0, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &local_16,
    });
    engine.draw_3d(&st, &wall, None).unwrap();
    engine.end_clustered_view();

    // View 2: negative-X overhanging mirror clustered view in the SAME flush
    engine.clear(
        ClearFlags::COLOR_AND_DEPTH,
        [0.0, 0.0, 0.0, 1.0],
        1.0,
        Some(ScissorRect {
            x: 0,
            y: 0,
            width: 80,
            height: 120,
        }),
    );
    let mut mirror_st = st.clone();
    mirror_st.proj_matrix = mirror_proj;
    mirror_st.pixel_viewport = overhang_vp;
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: mirror_proj,
        pixel_viewport: overhang_vp,
        near_z,
        far_z,
        sky_ambient: [0.0, 0.0, 0.0, 1.0],
        ground_ambient: [0.0, 0.0, 0.0, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &mirror_light,
    });
    engine.draw_3d(&mirror_st, &wall, None).unwrap();
    engine.end_clustered_view();

    engine.flush();
    assert_eq!(
        engine.last_flush_stats().scene_passes,
        1,
        "multiple clustered views + mirror sub-rect clear must stay inside ONE TBDR ScenePass: {:?}",
        engine.last_flush_stats()
    );
    let rgba_m = read_rgba(&mut engine, ReadbackSource::Scene);
    let mirror_lit_px = px_rgba(&rgba_m, 160, 10, 60);
    let mirror_dark_px = px_rgba(&rgba_m, 160, 70, 60);
    assert!(
        mirror_lit_px[1] > 140 && mirror_lit_px[0] < 10,
        "negative-X overhanging mirror light must illuminate x=10 green: {mirror_lit_px:?}"
    );
    assert!(
        mirror_dark_px[1] < 20,
        "opposite side of mirror must remain unlit: {mirror_dark_px:?}"
    );
}

#[test]
fn phase3_forward_hemi_12_lights_hemisphere_foliage_sky_isolation_grazing_and_debug_views() {
    let mut engine = new_test_engine(128, 128);
    let view_mat = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    let near_z = 1.0_f32;
    let far_z = 100.0_f32;
    let q = far_z / (far_z - near_z);
    let proj_mat = [
        1.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0, //
    ];
    let mk_quad = |z: f32, normal: [f32; 3], color: [u8; 4]| {
        [
            Vertex3D::new([-10.0, -10.0, z], normal, color, [0.0, 0.0], [0.0, 0.0]),
            Vertex3D::new([10.0, -10.0, z], normal, color, [1.0, 0.0], [0.0, 0.0]),
            Vertex3D::new([-10.0, 10.0, z], normal, color, [0.0, 1.0], [0.0, 0.0]),
            Vertex3D::new([10.0, 10.0, z], normal, color, [1.0, 1.0], [0.0, 0.0]),
        ]
    };
    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleStrip,
        is_rhw: false,
        has_normal: true,
        pixel_viewport: PixelViewport::full(128, 128),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        z_enable: false,
        lighting_enable: true,
        color_vertex: false,
        global_ambient: [0.0, 0.0, 0.0, 1.0],
        material: MaterialDesc::default(),
        ..Default::default()
    };
    st.stages[0].color_op = 2;
    st.stages[0].color_arg1 = 0;
    st.stages[1].color_op = 1;

    // 1. ForwardHemi with 12 simultaneous local lights (> 8) + hemisphere sky vs ground ambient.
    let local_12 = vec![
        LightDesc {
            kind: LightType::Point,
            position: [0.0, 0.0, 8.0],
            direction: [0.0, 0.0, 1.0],
            diffuse: [0.12, 0.0, 0.0, 1.0],
            ambient: [0.0; 4],
            attenuation: [1.0, 0.0, 0.0],
            range: 20.0,
            falloff: 1.0,
            theta: 0.0,
            phi: 0.0,
            grazing_lift: 0.0,
            ..LightDesc::default()
        };
        12
    ];
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0, 0.0, 0.0, 1.0],
        ground_ambient: [0.0, 0.0, 0.0, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &local_12,
    });
    engine
        .draw_3d(&st, &mk_quad(10.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    engine.end_forward_hemi_view();
    let p_12 = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);

    // Compare against 8 identical lights to prove lights 9..12 actually contributed!
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0, 0.0, 0.0, 1.0],
        ground_ambient: [0.0, 0.0, 0.0, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &local_12[..8],
    });
    engine
        .draw_3d(&st, &mk_quad(10.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    engine.end_forward_hemi_view();
    let p_8 = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    assert!(
        p_12[0] > p_8[0] + 10,
        "ForwardHemi 12 lights ({p_12:?}) must be measurably brighter than 8 lights ({p_8:?})"
    );

    // 2. Hemisphere ambient: sky (+Z) is blue, ground (-Z) is orange.
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0, 0.2, 0.9, 1.0],
        ground_ambient: [0.9, 0.4, 0.0, 1.0],
        hemi_up: [0.0, 1.0, 0.0],
        directional_lights: &[],
        local_lights: &[],
    });
    engine
        .draw_3d(&st, &mk_quad(10.0, [0.0, 1.0, 0.0], [255; 4]), None)
        .unwrap();
    let up_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st, &mk_quad(10.0, [0.0, -1.0, 0.0], [255; 4]), None)
        .unwrap();
    engine.end_forward_hemi_view();
    let down_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    assert!(
        up_px[2] > 180 && up_px[0] < 10 && down_px[0] > 180 && down_px[2] < 10,
        "hemisphere ambient must tint +up blue ({up_px:?}) and -up orange ({down_px:?})"
    );

    // 3. Foliage wrap diffuse + color_vertex AO vs standard surface on back-grazing normal (ndotl = -0.25).
    let dir_sun = [LightDesc {
        kind: LightType::Directional,
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0], // light travels +Z, so L = (0, 0, -1)
        diffuse: [1.0, 1.0, 1.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 0.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    }];
    let back_norm = [0.968_245_8, 0.0, 0.25]; // dot(N, L) = -0.25
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0; 4],
        ground_ambient: [0.0; 4],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &dir_sun,
        local_lights: &[],
    });
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st, &mk_quad(10.0, back_norm, [255; 4]), None)
        .unwrap();
    let std_back = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);

    let mut fol_st = st.clone();
    fol_st.semantic_material.flags |= SurfaceFlags::IS_FOLIAGE;
    fol_st.color_vertex = true;
    fol_st.diff_mat_src = 1;
    fol_st.amb_mat_src = 1;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(
            &fol_st,
            &mk_quad(10.0, back_norm, [255, 255, 255, 255]),
            None,
        )
        .unwrap();
    let fol_full_ao = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(
            &fol_st,
            &mk_quad(10.0, back_norm, [128, 128, 128, 255]),
            None,
        )
        .unwrap();
    let fol_half_ao = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    engine.end_forward_hemi_view();
    assert_eq!(std_back[0], 0, "non-foliage back-grazing normal must be 0");
    assert!(
        fol_full_ao[0] > 80 && fol_half_ao[0] > 15 && fol_full_ao[0] > fol_half_ao[0] + 20,
        "IS_FOLIAGE must wrap-light back-grazing normal ({fol_full_ao:?}) and respect color_vertex AO ({fol_half_ao:?})"
    );

    // 4. BeamShape grazing_lift brightens grazing spotlight vs standard Lambert.
    let mk_spot = |grazing_lift: f32| LightDesc {
        kind: LightType::Spot,
        position: [0.0, 0.0, 5.0],
        direction: [0.0, 0.0, 1.0],
        diffuse: [1.0, 1.0, 1.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 30.0,
        falloff: 1.0,
        theta: 1.0,
        phi: 1.4,
        grazing_lift,
        ..LightDesc::default()
    };
    let grazing_n = [0.995, 0.0, -0.1]; // ndotl ~ 0.1
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0; 4],
        ground_ambient: [0.0; 4],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &[mk_spot(0.0)],
    });
    engine
        .draw_3d(&st, &mk_quad(10.0, grazing_n, [255; 4]), None)
        .unwrap();
    engine.end_forward_hemi_view();
    let p_no_lift = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0; 4],
        ground_ambient: [0.0; 4],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &[mk_spot(0.45)],
    });
    engine
        .draw_3d(&st, &mk_quad(10.0, grazing_n, [255; 4]), None)
        .unwrap();
    engine.end_forward_hemi_view();
    let p_lift = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    assert!(
        p_lift[0] > p_no_lift[0] + 40,
        "BeamShape grazing_lift must lift grazing spotlight ({p_lift:?} vs {p_no_lift:?})"
    );

    // 4b. Smooth wrapped Lambert eliminates the hard black cliff on slightly back-tilted road crests
    // (`ndotl_raw ~ -0.08`), while true backfaces (`ndotl_raw ~ -0.95`) remain unlit.
    let slight_crest_n = [0.997, 0.0, 0.08]; // ndotl_raw ~ -0.08
    let backface_n = [0.0, 0.0, 1.0]; // ndotl_raw ~ -1.0
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0; 4],
        ground_ambient: [0.0; 4],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &[mk_spot(0.55)],
    });
    engine
        .draw_3d(&st, &mk_quad(10.0, slight_crest_n, [255; 4]), None)
        .unwrap();
    engine.end_forward_hemi_view();
    let p_crest = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.0; 4],
        ground_ambient: [0.0; 4],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &[mk_spot(0.55)],
    });
    engine
        .draw_3d(&st, &mk_quad(10.0, backface_n, [255; 4]), None)
        .unwrap();
    engine.end_forward_hemi_view();
    let p_back = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    assert!(
        p_crest[0] > 100 && p_back[0] <= 2,
        "wrapped Lambert must smoothly light slight crests ({p_crest:?}) while keeping backfaces dark ({p_back:?})"
    );

    // 5. IS_SKY isolation inside an active clustered view + LightClusterHeatmap & LinearDepth debug views.
    let green_world = [LightDesc {
        kind: LightType::Point,
        position: [0.0, 0.0, 8.0],
        direction: [0.0, 0.0, 1.0],
        diffuse: [0.0, 1.0, 0.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 12.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    }];
    let mut sky_st = st.clone();
    sky_st.semantic_material.flags |= SurfaceFlags::IS_SKY;
    sky_st.light_count = 1;
    sky_st.lights[0] = LightDesc {
        kind: LightType::Directional,
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0],
        diffuse: [0.8, 0.0, 0.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 0.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.0, 0.9, 0.0, 1.0],
        ground_ambient: [0.0, 0.9, 0.0, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &green_world,
    });
    engine
        .draw_3d(&sky_st, &mk_quad(10.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    let sky_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    assert!(
        sky_px[0] > 180 && sky_px[1] < 5,
        "IS_SKY must keep its red sky light and ignore green world lights/hemisphere ambient: {sky_px:?}"
    );

    // LightClusterHeatmap on clustered draw vs non-clustered IS_SKY draw
    engine.set_render_debug_view(RenderDebugView::LightClusterHeatmap);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st, &mk_quad(10.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    let hm_clustered = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    assert!(
        hm_clustered[1] > 100,
        "LightClusterHeatmap with 1 local light must tint teal/green: {hm_clustered:?}"
    );
    // Non-clustered IS_SKY draw under LightClusterHeatmap must NOT read cluster_data (stays dimmed red)
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&sky_st, &mk_quad(10.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    let hm_sky = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    assert!(
        hm_sky[0] > hm_sky[1] && hm_sky[1] < 10,
        "non-clustered IS_SKY under LightClusterHeatmap must render dimmed red without reading cluster_data: {hm_sky:?}"
    );

    // LinearDepth debug view: z=50 must be brighter than z=5
    engine.set_render_debug_view(RenderDebugView::LinearDepth);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st, &mk_quad(5.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    let z_near_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st, &mk_quad(50.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    let z_far_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 64);
    engine.end_clustered_view();
    engine.set_render_debug_view(RenderDebugView::Off);
    assert!(
        z_far_px[0] > z_near_px[0] + 40 && z_far_px[0] == z_far_px[1] && z_far_px[1] == z_far_px[2],
        "LinearDepth must render monotonic grayscale depth (near={z_near_px:?}, far={z_far_px:?})"
    );

    // 5. Clustered Spot-cone culling + top-down Y tile parity + planar-mirror view-mismatch
    //    ForwardHemi fallback + lazy empty-view skipping (zero orphaned LightCull dispatches).
    let top_spot = LightDesc {
        kind: LightType::Spot,
        position: [0.0, 6.0, 4.0],
        direction: [0.0, 0.0, 1.0],
        diffuse: [0.0, 0.0, 1.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 20.0,
        theta: 0.35,
        phi: 0.60,
        falloff: 1.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };
    let dir_red = LightDesc {
        kind: LightType::Directional,
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0],
        diffuse: [0.8, 0.0, 0.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 1000.0,
        theta: 0.0,
        phi: 0.0,
        falloff: 1.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: st.view_matrix,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.0, 0.0, 0.0, 1.0],
        ground_ambient: [0.0, 0.0, 0.0, 1.0],
        hemi_up: [0.0, 1.0, 0.0],
        directional_lights: &[],
        local_lights: &[top_spot],
    });
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st, &mk_quad(10.0, [0.0, 0.0, -1.0], [255; 4]), None)
        .unwrap();
    let spot_img = read_rgba(&mut engine, ReadbackSource::Scene);
    // Top half of quad (y=24 -> +Y world) must catch the blue spot; bottom half (y=104 -> -Y world) must stay dark.
    let top_px = px_rgba(&spot_img, 128, 64, 24);
    let bot_px = px_rgba(&spot_img, 128, 64, 104);
    assert!(
        top_px[2] > 140 && bot_px[2] < 10,
        "clustered Spot aimed at +Y must light top pixel (y=24={top_px:?}) and cull bottom pixel (y=104={bot_px:?})"
    );
    engine.end_clustered_view();

    // Planar-mirror view-mismatch fallback: draw with a different view_matrix inside a Clustered
    // view must fall back to ForwardHemi (directional red light + green hemisphere, ignoring local blue spot).
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: st.view_matrix,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.0, 0.35, 0.0, 1.0],
        ground_ambient: [0.0, 0.35, 0.0, 1.0],
        hemi_up: [0.0, 1.0, 0.0],
        directional_lights: &[dir_red],
        local_lights: &[top_spot],
    });
    let mut mirror_portal_st = st.clone();
    mirror_portal_st.view_matrix[12] = 0.05; // differs from culled view_matrix -> triggers fallback
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(
            &mirror_portal_st,
            &mk_quad(10.0, [0.0, 0.0, -1.0], [255; 4]),
            None,
        )
        .unwrap();
    let fb_px = px_rgba(&read_rgba(&mut engine, ReadbackSource::Scene), 128, 64, 24);
    engine.end_clustered_view();
    assert!(
        fb_px[0] > 120 && fb_px[1] > 40 && fb_px[2] < 10,
        "planar-mirror view_matrix mismatch must fall back to directional+hemisphere ForwardHemi (got {fb_px:?})"
    );

    // Empty clustered view (begin + end with zero 3D draws) must NOT dispatch an orphaned LightCull pass.
    let _ = engine.present();
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: st.view_matrix,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.0; 4],
        ground_ambient: [0.0; 4],
        hemi_up: [0.0, 1.0, 0.0],
        directional_lights: &[dir_red],
        local_lights: &[top_spot],
    });
    engine.end_clustered_view();
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let _ = engine.present();
    assert!(
        !engine
            .last_pass_timings()
            .iter()
            .any(|p| p.label == "LightCull"),
        "empty clustered view must not dispatch an orphaned LightCull pass, got {:?}",
        engine.last_pass_timings()
    );
}

#[test]
fn phase4_csm_opaque_cutout_mid_flush_classic_mirror_isolation_and_debug_view() {
    use openkor_math::Vec3;
    use openkor_render::{
        CsmCameraBasis, CsmCascadeCache, CsmPlanInput, Rgba8MipLevel, ShadowDrawDesc,
        ShadowQuality, TextureColorSpace,
    };

    let mut engine = new_test_engine_msaa(128, 128, 1);
    engine.set_shadow_quality(ShadowQuality::High);
    assert_eq!(engine.shadow_quality(), ShadowQuality::High);
    assert!(engine.effective_shadow_resolution() > 0);

    // Top-down camera at (0, 0, 20) looking straight down -Z_world (+Z_view = -Z_world, +X = +X, +Y = +Y).
    let view_mat: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, -1.0, 0.0, // col 2
        0.0, 0.0, 20.0, 1.0, // col 3
    ];
    // Perspective projection mapping +/-10 at z_view=20 to NDC +/-1.0 (`sx = sy = 2.0`).
    let near_z = 1.0_f32;
    let far_z = 200.0_f32;
    let q = far_z / (far_z - near_z);
    let proj_mat: [f32; 16] = [
        2.0,
        0.0,
        0.0,
        0.0, // col 0
        0.0,
        2.0,
        0.0,
        0.0, // col 1
        0.0,
        0.0,
        q,
        1.0, // col 2
        0.0,
        0.0,
        -q * near_z,
        0.0, // col 3
    ];

    let cam_basis = CsmCameraBasis {
        world_pos: Vec3::new(0.0, 0.0, 20.0),
        right: Vec3::new(1.0, 0.0, 0.0),
        forward: Vec3::new(0.0, 0.0, -1.0),
        up: Vec3::new(0.0, 1.0, 0.0),
        tan_half_x: 0.5,
        tan_half_y: 0.5,
    };
    let sun_dir = Vec3::new(0.0, 0.0, -1.0);

    // Helper: horizontal XY quad at height z with normal +Z.
    let mk_xy_quad = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32| -> [Vertex3D; 6] {
        let v = |x: f32, y: f32, u: f32, vv: f32| Vertex3D {
            pos: [x, y, z],
            normal: [0.0, 0.0, 1.0],
            color: [255, 255, 255, 255],
            uv0: [u, vv],
            uv1: [0.0, 0.0],
        };
        [
            v(x0, y0, 0.0, 0.0),
            v(x1, y0, 1.0, 0.0),
            v(x1, y1, 1.0, 1.0),
            v(x0, y0, 0.0, 0.0),
            v(x1, y1, 1.0, 1.0),
            v(x0, y1, 0.0, 1.0),
        ]
    };

    // 4x4 cutout texture: left half (u < 0.5) opaque white, right half (u >= 0.5) alpha=0 transparent.
    let mut cutout_rgba = vec![0u8; 4 * 4 * 4];
    for y in 0..4 {
        for x in 0..4 {
            let idx = (y * 4 + x) * 4;
            if x < 2 {
                cutout_rgba[idx..idx + 4].copy_from_slice(&[255, 255, 255, 255]);
            } else {
                cutout_rgba[idx..idx + 4].copy_from_slice(&[255, 255, 255, 0]);
            }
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
        .expect("cutout tex upload");

    let floor_verts = mk_xy_quad(-12.0, 12.0, -12.0, 12.0, 0.0);
    let occ_opaque = mk_xy_quad(-7.0, -3.0, -2.0, 2.0, 5.0);
    let occ_cutout = mk_xy_quad(3.0, 7.0, -2.0, 2.0, 5.0);
    let occ_tall = mk_xy_quad(-2.0, 2.0, 3.0, 7.0, 350.0);

    let sun_light = LightDesc {
        kind: LightType::Directional,
        position: [0.0; 3],
        direction: [0.0, 0.0, -1.0],
        diffuse: [1.0, 1.0, 1.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 0.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };
    let green_local = LightDesc {
        kind: LightType::Point,
        position: [-5.0, 0.0, 2.0],
        direction: [0.0, 0.0, -1.0],
        diffuse: [0.0, 0.75, 0.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 6.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };

    let mut base_state = Draw3DState {
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        has_normal: true,
        lighting_enable: true,
        color_vertex: false,
        global_ambient: [0.12, 0.12, 0.12, 1.0],
        ..Draw3DState::default()
    };
    base_state.material.diffuse = [1.0, 1.0, 1.0, 1.0];
    base_state.material.ambient = [1.0, 1.0, 1.0, 1.0];
    base_state.stages[0].color_op = 2; // SelectArg1
    base_state.stages[0].color_arg1 = 0; // Diffuse
    base_state.semantic_material.flags = SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW;

    let mut cache = CsmCascadeCache::new();
    let plan = cache.plan_frame(&CsmPlanInput {
        quality: ShadowQuality::High,
        map_resolution: engine.effective_shadow_resolution(),
        camera: cam_basis,
        light_dir: sun_dir,
        is_night: false,
        strength: 1.0,
        fog_end: 500.0,
    });
    assert!(plan.is_enabled());

    // Render all 3 cascades, forcing a mid-frame `flush()` right in the middle of cascade 0!
    let render_csm_and_clustered = |engine: &mut RenderEngine| -> Vec<u8> {
        for (c, &task) in plan.cascades.iter().enumerate().take(plan.active_cascades) {
            engine.begin_shadow_cascade(task.layer, &task.light_view_proj);
            engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_opaque, None);
            if c == 0 {
                // Mid-frame flush must NOT erase `occ_opaque`; subsequent draws resume with LoadOp::Load!
                engine.flush();
            }
            engine.draw_shadow_3d(
                &ShadowDrawDesc {
                    cutout_texture: Some(cutout_tex),
                    address_u: TexAddress::Clamp,
                    address_v: TexAddress::Clamp,
                    ..ShadowDrawDesc::default()
                },
                &occ_cutout,
                None,
            );
            engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_tall, None);
            engine.end_shadow_cascade();
        }
        engine.set_csm_shadow_uniforms(&plan.uniforms);

        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view_mat,
            proj_matrix: proj_mat,
            pixel_viewport: PixelViewport::full(128, 128),
            near_z,
            far_z,
            sky_ambient: [0.12, 0.12, 0.12, 1.0],
            ground_ambient: [0.12, 0.12, 0.12, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[sun_light],
            local_lights: &[green_local],
        });
        engine.draw_3d(&base_state, &floor_verts, None).unwrap();
        engine.end_clustered_view();
        engine.present().unwrap();
        read_rgba(engine, ReadbackSource::Scene)
    };

    let fb1 = render_csm_and_clustered(&mut engine);
    let flush_stats = engine.last_flush_stats();
    let timings = engine.last_pass_timings().to_vec();
    let fb2 = render_csm_and_clustered(&mut engine);
    assert_eq!(
        fb1, fb2,
        "CSM offscreen rendering must be byte-identical across repeated runs"
    );

    // Verify PassProfiler aggregates all 3 cascades + mid-frame flush into ONE "ShadowCSM" row,
    // and main ScenePass stays unbroken with TBDR StoreOp::Discard!
    let csm_rows = timings.iter().filter(|t| t.label == "ShadowCSM").count();
    assert_eq!(
        csm_rows, 1,
        "PassProfiler must aggregate all CSM cascades + mid-frame flush into one ShadowCSM row: {timings:?}"
    );
    assert_eq!(
        flush_stats.scene_passes, 1,
        "main ScenePass must remain a single unbroken pass: {flush_stats:?}"
    );
    assert!(
        flush_stats.depth_discards >= 1,
        "main ScenePass must preserve TBDR depth StoreOp::Discard: {flush_stats:?}"
    );

    // Map world (x, y) at z=0 to 128x128 pixel coordinates: x in [-10, 10] -> px [0, 128], y in [-10, 10] -> py [128, 0].
    let sample_world = |fb: &[u8], wx: f32, wy: f32| -> [u8; 4] {
        let px = (((wx / 10.0) * 0.5 + 0.5) * 128.0).clamp(0.0, 127.0) as u32;
        let py = ((0.5 - (wy / 10.0) * 0.5) * 128.0).clamp(0.0, 127.0) as u32;
        px_rgba(fb, 128, px, py)
    };

    let p_lit = sample_world(&fb1, 0.0, -5.0);
    let p_opaque = sample_world(&fb1, -5.0, 0.0);
    let p_cutout_solid = sample_world(&fb1, 4.0, 0.0);
    let p_cutout_hole = sample_world(&fb1, 6.0, 0.0);
    let p_tall = sample_world(&fb1, 0.0, 5.0);

    assert!(
        p_lit[0] > 180 && p_lit[1] > 180 && p_lit[2] > 180,
        "unshadowed sunlit floor must be bright white: {p_lit:?}"
    );
    assert!(
        p_opaque[0] < 120 && p_opaque[1] > p_opaque[0] + 40,
        "opaque caster before mid-frame flush must darken sun diffuse while keeping green local light + ambient: {p_opaque:?}"
    );
    assert!(
        p_cutout_solid[0] < 120 && p_cutout_hole[0] > 180,
        "cutout occluder must shadow solid half ({p_cutout_solid:?}) and pass light through transparent half ({p_cutout_hole:?})"
    );
    assert!(
        p_tall[0] < 120,
        "tall 350 m upwind caster must stamp valid depth without clipping/warping: {p_tall:?}"
    );

    // Classic mode (`end_clustered_view`, directional sun in `state.lights[0]`): must ALSO receive CSM shadow!
    let mut classic_st = base_state.clone();
    classic_st.light_count = 1;
    classic_st.lights[0] = sun_light;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&classic_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_classic = read_rgba(&mut engine, ReadbackSource::Scene);
    let c_lit = sample_world(&fb_classic, 0.0, -5.0);
    let c_sh = sample_world(&fb_classic, -5.0, 0.0);
    assert!(
        c_lit[0] > 180 && c_sh[0] < 120,
        "Classic lighting mode with CSM enabled must darken directional shadow (lit={c_lit:?}, sh={c_sh:?})"
    );

    // ForwardHemi (cab interior) and IS_SKY must remain UNSHADOWED!
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
        sky_ambient: [0.12; 4],
        ground_ambient: [0.12; 4],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[sun_light],
        local_lights: &[],
    });
    engine.draw_3d(&base_state, &floor_verts, None).unwrap();
    engine.end_forward_hemi_view();
    engine.present().unwrap();
    let fb_hemi = read_rgba(&mut engine, ReadbackSource::Scene);
    let h_under_occ = sample_world(&fb_hemi, -5.0, 0.0);
    assert!(
        h_under_occ[0] > 180,
        "ForwardHemi cab interior must remain unshadowed by world CSM: {h_under_occ:?}"
    );

    let mut sky_st = classic_st.clone();
    sky_st.semantic_material.flags |= SurfaceFlags::IS_SKY;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&sky_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_sky = read_rgba(&mut engine, ReadbackSource::Scene);
    let s_under_occ = sample_world(&fb_sky, -5.0, 0.0);
    assert!(
        s_under_occ[0] > 180,
        "IS_SKY must remain unshadowed by world CSM: {s_under_occ:?}"
    );

    // Mirror subview (negated X projection): world-space UV selection must still shadow (-5, 0) cleanly!
    let mut mirror_proj = proj_mat;
    mirror_proj[0] = -mirror_proj[0];
    let mut mirror_st = classic_st.clone();
    mirror_st.proj_matrix = mirror_proj;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&mirror_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_mirror = read_rgba(&mut engine, ReadbackSource::Scene);
    // Because X is mirrored, world (-5, 0) appears at +5 on screen!
    let m_sh = sample_world(&fb_mirror, 5.0, 0.0);
    let m_lit = sample_world(&fb_mirror, 0.0, -5.0);
    assert!(
        m_lit[0] > 180 && m_sh[0] < 120,
        "mirrored subview must receive accurate world-space CSM shadow (lit={m_lit:?}, sh={m_sh:?})"
    );

    // ShadowCascades debug view (`RenderDebugView::ShadowCascades`): cascade 0 tints green on
    // shadow-receiving world geometry, while non-shadow-receiving surfaces (cab / chase panel)
    // remain un-tinted!
    engine.set_render_debug_view(RenderDebugView::ShadowCascades);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&classic_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_dbg = read_rgba(&mut engine, ReadbackSource::Scene);
    let dbg_px = sample_world(&fb_dbg, 0.0, 0.0);
    assert!(
        dbg_px[1] > dbg_px[0] + 40 && dbg_px[1] > dbg_px[2] + 40,
        "ShadowCascades debug view must tint cascade 0 green: {dbg_px:?}"
    );

    let mut no_recv_st = classic_st.clone();
    no_recv_st.semantic_material.flags &= !SurfaceFlags::RECEIVES_SHADOW;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&no_recv_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_no_recv_dbg = read_rgba(&mut engine, ReadbackSource::Scene);
    let no_recv_dbg_px = sample_world(&fb_no_recv_dbg, -5.0, 0.0);
    engine.set_render_debug_view(RenderDebugView::Off);
    assert!(
        no_recv_dbg_px[0] > 180 && (no_recv_dbg_px[1] as i32 - no_recv_dbg_px[0] as i32).abs() < 15,
        "surfaces without RECEIVES_SHADOW (cab/HUD) must stay untinted in ShadowCascades debug view: {no_recv_dbg_px:?}"
    );

    // Re-opening cascade 0 as empty MUST clear prior depth (1.0) so old frame shadows never ghost!
    for &task in plan.cascades.iter().take(plan.active_cascades) {
        engine.begin_shadow_cascade(task.layer, &task.light_view_proj);
        engine.end_shadow_cascade();
    }
    engine.set_csm_shadow_uniforms(&plan.uniforms);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&classic_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_cleared = read_rgba(&mut engine, ReadbackSource::Scene);
    let cleared_px = sample_world(&fb_cleared, -5.0, 0.0);
    assert!(
        cleared_px[0] > 180,
        "re-opening empty cascades must clear prior depth to 1.0 (no ghost shadows): {cleared_px:?}"
    );

    // ShadowQuality::Off restores full unshadowed brightness!
    engine.set_shadow_quality(ShadowQuality::Off);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&classic_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_off = read_rgba(&mut engine, ReadbackSource::Scene);
    let off_px = sample_world(&fb_off, -5.0, 0.0);
    assert!(
        off_px[0] > 180,
        "ShadowQuality::Off must match unshadowed output: {off_px:?}"
    );
}

#[test]
fn phase4_spot_shadow_atlas_water_glass_and_debug_preview() {
    use openkor_render::{
        CsmCameraBasis, CsmCascadeCache, CsmPlanInput, CsmShadowUniforms, ShadowDrawDesc,
        ShadowQuality,
    };

    let mut engine = new_test_engine(128, 128);
    engine.set_shadow_quality(ShadowQuality::High);
    let layout = engine.effective_spot_atlas_layout();
    assert!(layout.is_enabled());
    assert_eq!(layout.max_slots, 8);

    // Top-down camera at (0, 0, 20) looking straight down (-Z) onto world XY in [-10, 10]^2.
    let view_mat: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 0.0, 20.0, 1.0,
    ];
    let near_z = 1.0_f32;
    let far_z = 100.0_f32;
    let q = far_z / (far_z - near_z);
    let proj_mat: [f32; 16] = [
        2.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        2.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0,
    ];

    let mk_xy_quad = |x0: f32, x1: f32, y0: f32, y1: f32, z: f32| -> [Vertex3D; 6] {
        let v = |x: f32, y: f32, u: f32, vv: f32| Vertex3D {
            pos: [x, y, z],
            normal: [0.0, 0.0, 1.0],
            color: [255, 255, 255, 255],
            uv0: [u, vv],
            uv1: [0.0, 0.0],
        };
        [
            v(x0, y0, 0.0, 0.0),
            v(x1, y0, 1.0, 0.0),
            v(x1, y1, 1.0, 1.0),
            v(x0, y0, 0.0, 0.0),
            v(x1, y1, 1.0, 1.0),
            v(x0, y1, 0.0, 1.0),
        ]
    };

    let floor_verts = mk_xy_quad(-12.0, 12.0, -12.0, 12.0, 0.0);
    let occ_left = mk_xy_quad(-6.5, -3.5, -1.5, 1.5, 4.0);
    let occ_right = mk_xy_quad(3.5, 6.5, -1.5, 1.5, 4.0);

    // Two downward spotlights: slot 0 over (-5, 0), slot 3 (sparse!) over (+5, 0).
    let (vp0, _) = openkor_render::build_spot_shadow_matrix(
        openkor_math::Vec3::new(-5.0, 0.0, 12.0),
        openkor_math::Vec3::new(0.0, 0.0, -1.0),
        0.5,
        30.0,
        70.0_f32.to_radians(),
    );
    let (vp3, _) = openkor_render::build_spot_shadow_matrix(
        openkor_math::Vec3::new(5.0, 0.0, 12.0),
        openkor_math::Vec3::new(0.0, 0.0, -1.0),
        0.5,
        30.0,
        70.0_f32.to_radians(),
    );
    let inv_tile = 1.0 / (layout.tile_size.max(1) as f32);
    let texel_per_m = 2.0 * (35.0_f32.to_radians()).tan() * inv_tile;

    let mut spot_uniforms = openkor_render::SpotShadowUniforms::default();
    spot_uniforms.slots[0] = openkor_render::SpotShadowSlotUniform {
        light_view_proj: vp0,
        uv_rect: layout.tile_uv_rect(0),
        bias_params: [
            texel_per_m,
            openkor_render::SPOT_RECEIVER_DEPTH_BIAS_NDC,
            1.5,
            inv_tile,
        ],
    };
    spot_uniforms.slots[3] = openkor_render::SpotShadowSlotUniform {
        light_view_proj: vp3,
        uv_rect: layout.tile_uv_rect(3),
        bias_params: [
            texel_per_m,
            openkor_render::SPOT_RECEIVER_DEPTH_BIAS_NDC,
            1.5,
            inv_tile,
        ],
    };
    // Sparse active_slot_mask = bits 0 and 3!
    let grid_packed = (layout.grid_cols & 0xFF) | ((layout.grid_rows & 0xFF) << 8);
    spot_uniforms.meta = [(1u32 << 0) | (1u32 << 3), 1, 1, grid_packed];

    let spot_left = LightDesc {
        kind: LightType::Spot,
        position: [-5.0, 0.0, 12.0],
        direction: [0.0, 0.0, -1.0],
        diffuse: [1.0, 0.95, 0.9, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 30.0,
        falloff: 1.0,
        theta: 50.0_f32.to_radians(),
        phi: 70.0_f32.to_radians(),
        grazing_lift: 0.0,
        shadow_slot: 0,
        shadow_strength: 1.0,
    };
    let spot_right = LightDesc {
        position: [5.0, 0.0, 12.0],
        shadow_slot: 3,
        ..spot_left
    };

    let mut base_state = Draw3DState {
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        has_normal: true,
        lighting_enable: true,
        color_vertex: false,
        global_ambient: [0.08, 0.08, 0.08, 1.0],
        ..Draw3DState::default()
    };
    base_state.material.diffuse = [1.0, 1.0, 1.0, 1.0];
    base_state.material.ambient = [1.0, 1.0, 1.0, 1.0];
    base_state.stages[0].color_op = 2; // SelectArg1
    base_state.stages[0].color_arg1 = 0; // Diffuse
    base_state.semantic_material.flags = SurfaceFlags::CASTS_SHADOW | SurfaceFlags::RECEIVES_SHADOW;

    // 1. CSM intentionally DISABLED (`CsmShadowUniforms::default()` -> dusk/dawn/spot-only)!
    // Frame 1: render BOTH dirty tile 0 and tile 3 in ONE coalesced ShadowSpot pass.
    engine.set_csm_shadow_uniforms(&CsmShadowUniforms::default());
    engine.begin_spot_shadow_tile(0, layout.tile_viewport(0), &vp0);
    engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left, None);
    engine.end_spot_shadow_tile();
    engine.begin_spot_shadow_tile(3, layout.tile_viewport(3), &vp3);
    engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_right, None);
    engine.end_spot_shadow_tile();
    engine.set_spot_shadow_uniforms(&spot_uniforms);

    let draw_spot_frame = |eng: &mut RenderEngine| -> Vec<u8> {
        eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view_mat,
            proj_matrix: proj_mat,
            pixel_viewport: PixelViewport::full(128, 128),
            near_z,
            far_z,
            sky_ambient: [0.08, 0.08, 0.08, 1.0],
            ground_ambient: [0.08, 0.08, 0.08, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[],
            local_lights: &[spot_left, spot_right],
        });
        eng.draw_3d(&base_state, &floor_verts, None).unwrap();
        eng.end_clustered_view();
        eng.present().unwrap();
        read_rgba(eng, ReadbackSource::Scene)
    };

    let fb1 = draw_spot_frame(&mut engine);
    let sample_world = |fb: &[u8], wx: f32, wy: f32| -> [u8; 4] {
        let px = (((wx / 10.0) * 0.5 + 0.5) * 128.0).clamp(0.0, 127.0) as u32;
        let py = ((0.5 - (wy / 10.0) * 0.5) * 128.0).clamp(0.0, 127.0) as u32;
        px_rgba(fb, 128, px, py)
    };

    // Both occluded spots (-5, 0) and (+5, 0) MUST darken even with CSM disabled, while adjacent
    // lit floor (-5, 4) and (+5, 4) stay bright!
    let p_l_sh = sample_world(&fb1, -5.0, 0.0);
    let p_l_lit = sample_world(&fb1, -5.0, 4.0);
    let p_r_sh = sample_world(&fb1, 5.0, 0.0);
    let p_r_lit = sample_world(&fb1, 5.0, 4.0);
    assert!(
        p_l_sh[0] < 100 && p_l_lit[0] > 180,
        "slot 0 spotlight must shadow occluded pixel with CSM off (sh={p_l_sh:?}, lit={p_l_lit:?})"
    );
    assert!(
        p_r_sh[0] < 100 && p_r_lit[0] > 180,
        "sparse slot 3 spotlight must shadow occluded pixel with CSM off (sh={p_r_sh:?}, lit={p_r_lit:?})"
    );

    // 2. Frame 2: incremental update! Re-render dirty tile 0 WITH a mid-frame flush partway through
    // AND an empty dirty tile 2 (0 casters -> shadow_obj_bg == None if flushed alone), while
    // leaving CACHED tile 3 completely untouched!
    let occ_left_upper = mk_xy_quad(-6.5, -3.5, 2.5, 5.5, 4.0);
    engine.begin_spot_shadow_tile(0, layout.tile_viewport(0), &vp0);
    engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left, None);
    engine.flush(); // Mid-frame flush must NOT erase `occ_left` on tile 0!
    engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left_upper, None);
    engine.end_spot_shadow_tile();
    engine.begin_spot_shadow_tile(2, layout.tile_viewport(2), &vp0);
    engine.end_spot_shadow_tile();
    engine.set_spot_shadow_uniforms(&spot_uniforms);

    let fb2 = draw_spot_frame(&mut engine);
    let flush_stats = engine.last_flush_stats();
    let timings = engine.last_pass_timings().to_vec();
    assert_eq!(
        timings.iter().filter(|t| t.label == "ShadowSpot").count(),
        1,
        "PassProfiler must aggregate mid-frame spot flushes into one ShadowSpot row: {timings:?}"
    );
    assert_eq!(flush_stats.scene_passes, 1);
    assert!(flush_stats.depth_discards >= 1);

    // Tile 0 has BOTH occ_left (-5, 0) and occ_left_upper (-5, 4) shadowed, AND untouched cached
    // tile 3 STILL shadows (+5, 0)!
    assert!(
        sample_world(&fb2, -5.0, 0.0)[0] < 100 && sample_world(&fb2, -5.0, 4.0)[0] < 100,
        "mid-frame flush must preserve earlier casters in tile 0"
    );
    assert!(
        sample_world(&fb2, 5.0, 0.0)[0] < 100 && sample_world(&fb2, 5.0, 4.0)[0] > 180,
        "incremental tile-0 update must preserve untouched cached tile 3 intact"
    );

    // Determinism: identical frame 2 re-execution produces byte-identical RGBA8 readback.
    engine.begin_spot_shadow_tile(0, layout.tile_viewport(0), &vp0);
    engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left, None);
    engine.flush();
    engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left_upper, None);
    engine.end_spot_shadow_tile();
    let fb2_repeat = draw_spot_frame(&mut engine);
    assert_eq!(
        fb2, fb2_repeat,
        "spot shadow rendering must be byte-identical"
    );

    // Clearing tile 0 as EMPTY (0 casters, shadow_obj_bg == None) MUST wipe its previous depth!
    engine.begin_spot_shadow_tile(0, layout.tile_viewport(0), &vp0);
    engine.end_spot_shadow_tile();
    let fb_empty_clear = draw_spot_frame(&mut engine);
    assert!(
        sample_world(&fb_empty_clear, -5.0, 0.0)[0] > 180
            && sample_world(&fb_empty_clear, 5.0, 0.0)[0] < 100,
        "empty dirty tile 0 must clear to 1.0 without disturbing cached tile 3"
    );

    // `invalidate_spot_shadow_atlas()` MUST trigger `full_clear = true` on the next spot pass,
    // clearing untouched cached tile 3 back to 1.0 when only tile 0 renders.
    engine.invalidate_spot_shadow_atlas();
    engine.begin_spot_shadow_tile(0, layout.tile_viewport(0), &vp0);
    engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left, None);
    engine.end_spot_shadow_tile();
    let fb_invalidated = draw_spot_frame(&mut engine);
    assert!(
        sample_world(&fb_invalidated, -5.0, 0.0)[0] < 100
            && sample_world(&fb_invalidated, 5.0, 0.0)[0] > 180,
        "invalidate_spot_shadow_atlas must full-clear untouched tile 3 to 1.0 while rasterizing tile 0"
    );

    // 3. Unlit IS_WATER and lit translucent Glass shadow reception under CSM (with zero
    //    self-shadowing from translucent glass)!
    let sun_dir = openkor_math::Vec3::new(0.0, 0.0, -1.0);
    let mut csm_cache = CsmCascadeCache::new();
    let cam_basis = CsmCameraBasis {
        world_pos: openkor_math::Vec3::new(0.0, 0.0, 20.0),
        right: openkor_math::Vec3::new(1.0, 0.0, 0.0),
        forward: openkor_math::Vec3::new(0.0, 0.0, -1.0),
        up: openkor_math::Vec3::new(0.0, 1.0, 0.0),
        tan_half_x: 0.5,
        tan_half_y: 0.5,
    };
    let csm_plan = csm_cache.plan_frame(&CsmPlanInput {
        quality: ShadowQuality::High,
        map_resolution: engine.effective_shadow_resolution(),
        camera: cam_basis,
        light_dir: sun_dir,
        is_night: false,
        strength: 1.0,
        fog_end: 500.0,
    });
    for &task in csm_plan.cascades.iter().take(csm_plan.active_cascades) {
        engine.begin_shadow_cascade(task.layer, &task.light_view_proj);
        engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left, None);
        engine.end_shadow_cascade();
    }
    engine.set_csm_shadow_uniforms(&csm_plan.uniforms);
    engine.set_spot_shadow_uniforms(&openkor_render::SpotShadowUniforms::default());

    let mut water_st = base_state.clone();
    water_st.lighting_enable = false;
    water_st.color_vertex = true;
    water_st.semantic_material.flags = SurfaceFlags::IS_WATER | SurfaceFlags::RECEIVES_SHADOW;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&water_st, &floor_verts, None).unwrap();
    engine.present().unwrap();
    let fb_water = read_rgba(&mut engine, ReadbackSource::Scene);
    let w_sh = sample_world(&fb_water, -5.0, 0.0);
    let w_lit = sample_world(&fb_water, 5.0, 0.0);
    assert!(
        w_lit[0] > 230 && w_sh[0] > 90 && w_sh[0] < 190,
        "unlit IS_WATER must softly darken under CSM bridge (sh={w_sh:?}, lit={w_lit:?})"
    );

    // Lit 2-stage IS_WATER (`mat_sea0` path: Stage 0 lit base + Stage 1 sky reflection blended
    // via `BlendFactorAlpha` / `texture_factor` alpha) must darken Stage-1 sky reflection under CSM
    // without double-darkening Stage 0!
    let sun_light = LightDesc {
        kind: LightType::Directional,
        direction: [0.0, 0.0, -1.0],
        diffuse: [1.0, 1.0, 1.0, 1.0],
        ..LightDesc::default()
    };
    let white_refl_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 2,
                height: 2,
                pitch: 8,
                data: &[255u8; 16],
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Linear,
            },
        )
        .unwrap();
    let mut lit_water_st = base_state.clone();
    lit_water_st.lighting_enable = true;
    lit_water_st.color_vertex = false;
    lit_water_st.tex_factor = [1.0, 1.0, 1.0, 0.5];
    lit_water_st.stages[1].texture = white_refl_tex;
    lit_water_st.stages[1].color_op = 14; // BlendFactorAlpha: lerp(arg2=Current, arg1=Texture, tFactor.a)
    lit_water_st.stages[1].color_arg1 = 2; // Texture
    lit_water_st.stages[1].color_arg2 = 1; // Current
    lit_water_st.semantic_material.flags = SurfaceFlags::IS_WATER | SurfaceFlags::RECEIVES_SHADOW;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.1, 0.1, 0.1, 1.0],
        ground_ambient: [0.1, 0.1, 0.1, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[sun_light],
        local_lights: &[],
    });
    engine.draw_3d(&lit_water_st, &floor_verts, None).unwrap();
    engine.end_clustered_view();
    engine.present().unwrap();
    let fb_lit_water = read_rgba(&mut engine, ReadbackSource::Scene);
    let lw_sh = sample_world(&fb_lit_water, -5.0, 0.0);
    let lw_lit = sample_world(&fb_lit_water, 5.0, 0.0);
    // Compare against the exact same 2-stage material WITHOUT `IS_WATER` so we directly prove
    // Stage-1 reflection darkening (`mix(0.68, 1.0, dir_shadow)` on `t1.rgb`) darkens shadowed
    // water while leaving sunlit water identical!
    let mut non_water_st = lit_water_st.clone();
    non_water_st.semantic_material.flags = SurfaceFlags::RECEIVES_SHADOW;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.1, 0.1, 0.1, 1.0],
        ground_ambient: [0.1, 0.1, 0.1, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[sun_light],
        local_lights: &[],
    });
    engine.draw_3d(&non_water_st, &floor_verts, None).unwrap();
    engine.end_clustered_view();
    engine.present().unwrap();
    let fb_non_water = read_rgba(&mut engine, ReadbackSource::Scene);
    let nw_sh = sample_world(&fb_non_water, -5.0, 0.0);
    let nw_lit = sample_world(&fb_non_water, 5.0, 0.0);
    assert!(
        lw_lit == nw_lit && lw_lit[0] > 220 && lw_sh[0] + 20 < nw_sh[0],
        "lit 2-stage IS_WATER must darken Stage-1 reflection under CSM without altering sunlit pixels (water_sh={lw_sh:?}, non_water_sh={nw_sh:?}, water_lit={lw_lit:?})"
    );
    engine.destroy_texture(white_refl_tex);

    // Lit translucent Glass receives CSM shadow without casting shadow itself.
    let mut glass_st = base_state.clone();
    glass_st.alpha_blend_enable = true;
    glass_st.src_blend = BlendFactor::SrcAlpha;
    glass_st.dst_blend = BlendFactor::InvSrcAlpha;
    glass_st.z_write_enable = false;
    glass_st.material.diffuse = [1.0, 1.0, 1.0, 0.6];
    glass_st.semantic_material.flags =
        SurfaceFlags::REFRACTIVE_GLASS | SurfaceFlags::RECEIVES_SHADOW;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.1, 0.1, 0.1, 1.0],
        ground_ambient: [0.1, 0.1, 0.1, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[sun_light],
        local_lights: &[],
    });
    engine.draw_3d(&glass_st, &floor_verts, None).unwrap();
    engine.end_clustered_view();
    engine.present().unwrap();
    let fb_glass = read_rgba(&mut engine, ReadbackSource::Scene);
    assert!(
        sample_world(&fb_glass, -5.0, 0.0)[0] + 40 < sample_world(&fb_glass, 5.0, 0.0)[0],
        "lit translucent Glass must receive CSM shadows cleanly"
    );

    // 4. ShadowAtlas corner preview on final scene_ldr vs snapshot_scene() vs ShadowQuality::Off
    //    and on a tiny 96x64 target (clamped viewport, zero wgpu validation panic).
    engine.set_spot_shadow_uniforms(&spot_uniforms);
    engine.set_render_debug_view(RenderDebugView::ShadowAtlas);
    // Snapshot path (`discard_hdr = false`) must keep GrabbedScene clean (no debug PiP).
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.2, 0.2, 0.8, 1.0], 1.0, None);
    engine.snapshot_scene();
    engine.present().unwrap();
    let fb_snap = read_rgba(&mut engine, ReadbackSource::GrabbedScene);
    // Normal final resolve (`discard_hdr = true`) must draw the linearized atlas preview corner.
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.2, 0.2, 0.8, 1.0], 1.0, None);
    engine.resolve_hdr_to_ldr();
    engine.present().unwrap();
    let fb_preview = read_rgba(&mut engine, ReadbackSource::Scene);
    // Top-left pixel stays blue scene color; bottom-right corner carries the atlas preview on
    // final scene_ldr, whereas GrabbedScene (`discard_hdr = false`) stays clean blue!
    let tl = px_rgba(&fb_preview, 128, 4, 4);
    let br_preview = px_rgba(&fb_preview, 128, 110, 110);
    let br_snap = px_rgba(&fb_snap, 128, 110, 110);
    assert!(
        tl[2] > tl[0] + 40,
        "scene outside preview stays intact: {tl:?}"
    );
    assert_ne!(
        br_preview, br_snap,
        "ShadowAtlas corner preview must render on final scene_ldr but NOT into snapshot_scene()"
    );

    // Small 96x64 target + ShadowQuality::Off must never panic or divide by zero.
    engine.resize(96, 64);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.1, 0.1, 1.0], 1.0, None);
    engine.present().unwrap();
    engine.set_shadow_quality(ShadowQuality::Off);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.1, 0.1, 1.0], 1.0, None);
    engine.present().unwrap();
    engine.set_render_debug_view(RenderDebugView::Off);
}

#[test]
fn phase5_dynamic_env_cubemap_wet_roads_ggx_and_debug_views() {
    use openkor_math::{Mat3x4, Vec3};
    use openkor_render::{
        ForwardHemiViewDesc, ReflectionQuality, SemanticMaterial, SurfaceClass,
        build_env_probe_face_camera, env_probe_face_basis,
    };
    use openkor_scene::{PortalViewState, build_d3d_camera_matrices};

    let mut engine = new_test_engine_msaa(128, 128, 4);
    assert_eq!(engine.reflection_quality(), ReflectionQuality::Off);
    assert_eq!(engine.env_probe_resolution(), 0);

    engine.set_reflection_quality(ReflectionQuality::High);
    assert_eq!(engine.reflection_quality(), ReflectionQuality::High);
    assert_eq!(engine.env_probe_resolution(), 128);
    assert!(engine.warmup_core_pipelines() > 0);

    let quad_3d = |center: Vec3, right: Vec3, up: Vec3, half: f32, norm: Vec3, col: [u8; 4]| {
        let p0 = center - right * half - up * half;
        let p1 = center + right * half - up * half;
        let p2 = center + right * half + up * half;
        let p3 = center - right * half + up * half;
        let n = [norm.x, norm.y, norm.z];
        let v = |p: Vec3, uv: [f32; 2]| Vertex3D::new([p.x, p.y, p.z], n, col, uv, uv);
        [
            v(p0, [0.0, 1.0]),
            v(p1, [1.0, 1.0]),
            v(p2, [1.0, 0.0]),
            v(p0, [0.0, 1.0]),
            v(p2, [1.0, 0.0]),
            v(p3, [0.0, 0.0]),
        ]
    };

    // 2×2 cutout texture (left half transparent, right half opaque magenta) to prove 1× cutout
    // (`may_discard = true`) works inside `EnvProbe` even while main scene runs at 4× MSAA.
    let cutout_px: [u8; 16] = [
        0, 0, 0, 0, 255, 0, 255, 255, //
        0, 0, 0, 0, 255, 0, 255, 255,
    ];
    let cutout_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 2,
                height: 2,
                pitch: 8,
                data: &cutout_px,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: Some(0),
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();

    // 1. Render all 6 faces with distinct 2×2 quadrant colors (+right/+up=Red, -right/+up=Green,
    //    +right/-up=Blue, -right/-up=Yellow) so any intra-face U/V mirror or rotation is caught!
    //    On face 0, also exercise `clear(DEPTH)`, `draw_2d_quads` (no-op guard), `OpaqueCutout`
    //    at 1×, and a mid-frame `flush()` before the final quadrant to prove resume + mipgen!
    for face in 0..6usize {
        let (cam, _) =
            build_env_probe_face_camera(Vec3::ZERO, face, 128, 100.0, 600.0, -1, [1.0, 1.0, 1.0]);
        let (view_4x4, _) =
            build_d3d_camera_matrices(&cam.view_mat, &cam.proj_mat, cam.near_z, None);
        let root_view = PortalViewState::from_camera(&cam);
        let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, 128, 128]);
        let (right, fwd, up) = env_probe_face_basis(face);

        engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
            sky_ambient: [1.0, 1.0, 1.0, 1.0],
            ground_ambient: [1.0, 1.0, 1.0, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[],
            local_lights: &[],
        });
        engine.begin_env_probe_face(face as u8, [0.0, 0.0, 0.0, 1.0]);

        let mut st = Draw3DState {
            is_rhw: false,
            has_diffuse: true,
            has_normal: true,
            lighting_enable: false,
            color_vertex: true,
            z_enable: true,
            z_write_enable: true,
            z_func: CompareFunc::LessEqual,
            cull_mode: CullMode::None,
            primitive: PrimitiveType::TriangleList,
            view_matrix: view_4x4,
            proj_matrix: dev_vp.proj_4x4,
            pixel_viewport: PixelViewport::full(128, 128),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
            ..Default::default()
        };
        st.stages[0].color_op = 2; // SELECTARG1
        st.stages[0].color_arg1 = 0; // DIFFUSE

        let dist = 20.0_f32;
        let offset = 10.0_f32;
        let half = 9.5_f32;
        let quads: [(Vec3, [u8; 4]); 4] = [
            (fwd * dist + right * offset + up * offset, [255, 0, 0, 255]), // +R,+U Red
            (fwd * dist - right * offset + up * offset, [0, 255, 0, 255]), // -R,+U Green
            (fwd * dist + right * offset - up * offset, [0, 0, 255, 255]), // +R,-U Blue
            (
                fwd * dist - right * offset - up * offset,
                [255, 255, 0, 255],
            ), // -R,-U Yellow
        ];

        for (qi, &(center, col)) in quads.iter().enumerate() {
            if face == 0 && qi == 2 {
                // Exercise clear(DEPTH) + 2D no-op + 1× cutout + mid-frame flush inside face 0!
                engine.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None);
                let dummy_2d =
                    [Vertex2D::new([0.0, 0.0], [0.0, 0.0], [255; 4], [0.0, 0.0, 1.0, 1.0]); 3];
                engine.draw_2d_quads(
                    &Draw2DBatchDesc {
                        source: Quad2DSource::Solid,
                        logical_width: 128,
                        logical_height: 128,
                        output_box: ScissorRect {
                            x: 0,
                            y: 0,
                            width: 128,
                            height: 128,
                        },
                        filter: FilterMode::Nearest,
                        color_key: false,
                        sharp_2d: false,
                    },
                    &dummy_2d,
                );
                let mut cut_st = st.clone();
                cut_st.alpha_test_enable = true;
                cut_st.alpha_func = CompareFunc::Greater;
                cut_st.alpha_ref = 15;
                cut_st.stages[0].texture = cutout_tex;
                cut_st.stages[0].color_op = 2;
                cut_st.stages[0].color_arg1 = 2; // TEXTURE
                cut_st.stages[0].alpha_op = 2;
                cut_st.stages[0].alpha_arg1 = 2;
                let tiny = quad_3d(fwd * 40.0, right, up, 0.2, -fwd, [255; 4]);
                engine.draw_3d(&cut_st, &tiny, None).unwrap();
                engine.flush();
            }
            let verts = quad_3d(center, right, up, half, -fwd, col);
            engine.draw_3d(&st, &verts, None).unwrap();
        }
        engine.end_env_probe_face();
        engine.end_forward_hemi_view();
    }

    // Helper: render a single Chrome mirror quad whose reflected vector `R = reflect(-V, N)`
    // points along `target_dir` and return the center pixel RGBA.
    let mut sample_cubemap_dir = |target_dir: Vec3, roughness: f32| -> [u8; 4] {
        let dir = target_dir.normalized();
        // Place camera at `dir * 10` looking at origin (`V = dir`), quad at origin with normal `N = dir`
        // so `R = reflect(-dir, dir) = dir`!
        let ref_up = if dir.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let cam_fwd = -dir;
        let cam_right = cam_fwd.cross(ref_up).normalized();
        let cam_up = cam_right.cross(cam_fwd).normalized();
        let cam_pos = dir * 10.0;
        let cam_world = Mat3x4 {
            m: [
                cam_right.x,
                cam_right.y,
                cam_right.z,
                cam_fwd.x,
                cam_fwd.y,
                cam_fwd.z,
                cam_up.x,
                cam_up.y,
                cam_up.z,
                cam_pos.x,
                cam_pos.y,
                cam_pos.z,
            ],
        };
        let view_mat = cam_world.inverse();
        let proj_mat = openkor_render::build_perspective_proj(2.0, 2.0, false, Some(1.0));
        let cam = openkor_scene::VisibilityCamera {
            view_mat,
            proj_mat,
            viewport_width: 128,
            viewport_height: 128,
            near_z: 0.5,
            far_z: 200.0,
            has_d3d_device: true,
            ..Default::default()
        };
        let (view_4x4, _) =
            build_d3d_camera_matrices(&cam.view_mat, &cam.proj_mat, cam.near_z, None);
        let root_view = PortalViewState::from_camera(&cam);
        let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, 128, 128]);

        let mut st = Draw3DState {
            is_rhw: false,
            has_diffuse: false,
            has_normal: true,
            lighting_enable: true,
            color_vertex: false,
            z_enable: true,
            z_write_enable: true,
            z_func: CompareFunc::LessEqual,
            cull_mode: CullMode::None,
            primitive: PrimitiveType::TriangleList,
            view_matrix: view_4x4,
            proj_matrix: dev_vp.proj_4x4,
            pixel_viewport: PixelViewport::full(128, 128),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
            material: MaterialDesc {
                diffuse: [0.0, 0.0, 0.0, 1.0],
                ambient: [0.0, 0.0, 0.0, 1.0],
                emissive: [0.0, 0.0, 0.0, 1.0],
            },
            semantic_material: SemanticMaterial {
                class: SurfaceClass::Chrome,
                roughness,
                metallic: 1.0,
                clearcoat: 0.0,
                flags: SurfaceFlags::REFLECTIVE,
                ..SemanticMaterial::default()
            },
            ..Default::default()
        };
        st.stages[0].color_op = 2;
        st.stages[0].color_arg1 = 0;

        let verts = quad_3d(Vec3::ZERO, cam_right, cam_up, 8.0, dir, [255; 4]);
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view_4x4,
            proj_matrix: dev_vp.proj_4x4,
            pixel_viewport: PixelViewport::full(128, 128),
            near_z: 0.5,
            far_z: 200.0,
            sky_ambient: [0.0, 0.0, 0.0, 1.0],
            ground_ambient: [0.0, 0.0, 0.0, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[],
            local_lights: &[],
        });
        engine.draw_3d(&st, &verts, None).unwrap();
        engine.end_clustered_view();
        engine.present().unwrap();
        let fb = read_rgba(&mut engine, ReadbackSource::Scene);
        px_rgba(&fb, 128, 64, 64)
    };

    // Verify ALL 4 off-axis quadrants on ALL 6 faces reflect the exact expected color!
    for face in 0..6usize {
        let (right, fwd, up) = env_probe_face_basis(face);
        let q_ru = sample_cubemap_dir(fwd + right * 0.45 + up * 0.45, 0.04);
        let q_lu = sample_cubemap_dir(fwd - right * 0.45 + up * 0.45, 0.04);
        let q_rd = sample_cubemap_dir(fwd + right * 0.45 - up * 0.45, 0.04);
        let q_ld = sample_cubemap_dir(fwd - right * 0.45 - up * 0.45, 0.04);
        assert!(
            q_ru[0] > 80 && q_ru[1] < 20 && q_ru[2] < 20,
            "face {face} +R,+U must reflect RED, got {q_ru:?}"
        );
        assert!(
            q_lu[1] > 80 && q_lu[0] < 20 && q_lu[2] < 20,
            "face {face} -R,+U must reflect GREEN, got {q_lu:?}"
        );
        assert!(
            q_rd[2] > 80 && q_rd[0] < 20 && q_rd[1] < 20,
            "face {face} +R,-U must reflect BLUE, got {q_rd:?}"
        );
        assert!(
            q_ld[0] > 80 && q_ld[1] > 80 && q_ld[2] < 20,
            "face {face} -R,-U must reflect YELLOW, got {q_ld:?}"
        );
    }

    // Verify mip filtering: high roughness on face 0 center blends all 4 quadrant colors (R:G:B ≈ 2:2:1).
    let rough_px = sample_cubemap_dir(Vec3::new(1.0, 0.0, 0.0), 0.65);
    assert!(
        rough_px[0] > 20 && rough_px[1] > 20 && rough_px[2] > 10,
        "rough mip lookup must average all 4 quadrant colors via mip chain, got {rough_px:?}"
    );

    // Verify PassProfiler aggregates EnvProbe + main ScenePass discards transient MSAA/depth,
    // and populate a clean sky-blue horizon/zenith cubemap across all 6 faces for sections 2..4!
    for face in 0..6u8 {
        let col = if face == 3 {
            [0.08, 0.08, 0.08, 1.0]
        } else {
            [0.1, 0.4, 0.9, 1.0]
        };
        engine.begin_env_probe_face(face, col);
        engine.end_env_probe_face();
    }
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.present().unwrap();
    let stats = engine.last_flush_stats();
    assert_eq!(stats.scene_passes, 1);
    assert!(stats.depth_discards >= 1);
    let timings = engine.last_pass_timings();
    assert_eq!(
        timings.iter().filter(|t| t.label == "EnvProbe").count(),
        1,
        "PassProfiler must aggregate all 6 EnvProbe faces + mips into one row: {timings:?}"
    );

    // 2. Dry vs Wet horizontal vs vertical WET_SURFACE asphalt + post-combiner night GGX over dark road!
    let dark_asphalt_px = [24u8, 24, 24, 255].repeat(4);
    let dark_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 2,
                height: 2,
                pitch: 8,
                data: &dark_asphalt_px,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();

    // Camera at (0, -10, 4) looking at (0, 0, 0) where a horizontal road sits at z = 0,
    // plus a spotlight at (0, 10, 4) aimed toward (0, 0, 0) so H aligns near (0, 0, 1)!
    let cam_pos = Vec3::new(0.0, -10.0, 4.0);
    let cam_fwd = (Vec3::ZERO - cam_pos).normalized();
    let cam_right = cam_fwd.cross(Vec3::new(0.0, 0.0, 1.0)).normalized();
    let cam_up = cam_right.cross(cam_fwd).normalized();
    let cam_world = Mat3x4 {
        m: [
            cam_right.x,
            cam_right.y,
            cam_right.z,
            cam_fwd.x,
            cam_fwd.y,
            cam_fwd.z,
            cam_up.x,
            cam_up.y,
            cam_up.z,
            cam_pos.x,
            cam_pos.y,
            cam_pos.z,
        ],
    };
    let cam = openkor_scene::VisibilityCamera {
        view_mat: cam_world.inverse(),
        proj_mat: openkor_render::build_perspective_proj(1.5, 1.5, false, Some(1.0)),
        viewport_width: 128,
        viewport_height: 128,
        near_z: 0.5,
        far_z: 200.0,
        has_d3d_device: true,
        ..Default::default()
    };
    let (view_4x4, _) = build_d3d_camera_matrices(&cam.view_mat, &cam.proj_mat, cam.near_z, None);
    let root_view = PortalViewState::from_camera(&cam);
    let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, 128, 128]);

    let night_spot = LightDesc {
        kind: LightType::Spot,
        position: [0.0, 10.0, 4.0],
        direction: [0.0, -10.0 / 10.77, -4.0 / 10.77],
        diffuse: [2.5, 2.3, 2.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 60.0,
        falloff: 1.0,
        theta: 0.6,
        phi: 1.1,
        grazing_lift: 0.35,
        shadow_slot: -1,
        shadow_strength: 0.0,
    };

    let render_road = |eng: &mut RenderEngine,
                       sem: SemanticMaterial,
                       norm: Vec3,
                       lighting_enable: bool,
                       wet: f32,
                       rain: f32|
     -> [u8; 4] {
        eng.set_surface_wetness(wet, rain, 1.5);
        let mut st = Draw3DState {
            is_rhw: false,
            has_diffuse: !lighting_enable,
            has_normal: true,
            lighting_enable,
            color_vertex: !lighting_enable,
            z_enable: true,
            z_write_enable: true,
            z_func: CompareFunc::LessEqual,
            cull_mode: CullMode::None,
            primitive: PrimitiveType::TriangleList,
            view_matrix: view_4x4,
            proj_matrix: dev_vp.proj_4x4,
            pixel_viewport: PixelViewport::full(128, 128),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
            material: MaterialDesc {
                diffuse: [1.0, 1.0, 1.0, 1.0],
                ambient: [1.0, 1.0, 1.0, 1.0],
                emissive: [0.0, 0.0, 0.0, 1.0],
            },
            semantic_material: sem,
            ..Default::default()
        };
        st.stages[0].texture = dark_tex;
        st.stages[0].color_op = 4; // MODULATE
        st.stages[0].color_arg1 = 2;
        st.stages[0].color_arg2 = 0;

        let verts = quad_3d(
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            8.0,
            norm,
            [255; 4],
        );
        eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        eng.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: view_4x4,
            proj_matrix: dev_vp.proj_4x4,
            pixel_viewport: PixelViewport::full(128, 128),
            near_z: 0.5,
            far_z: 200.0,
            sky_ambient: [0.05, 0.05, 0.06, 1.0],
            ground_ambient: [0.03, 0.03, 0.04, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[],
            local_lights: &[night_spot],
        });
        eng.draw_3d(&st, &verts, None).unwrap();
        eng.end_clustered_view();
        eng.present().unwrap();
        let fb = read_rgba(eng, ReadbackSource::Scene);
        px_rgba(&fb, 128, 64, 64)
    };

    let asphalt_sem = SemanticMaterial {
        class: SurfaceClass::Asphalt,
        roughness: 0.85,
        metallic: 0.0,
        clearcoat: 0.0,
        flags: SurfaceFlags::WET_SURFACE | SurfaceFlags::RECEIVES_SHADOW,
        ..SemanticMaterial::default()
    };
    let dry_road = render_road(
        &mut engine,
        asphalt_sem,
        Vec3::new(0.0, 0.0, 1.0),
        true,
        0.0,
        0.0,
    );
    let wet_road = render_road(
        &mut engine,
        asphalt_sem,
        Vec3::new(0.0, 0.0, 1.0),
        true,
        1.0,
        1.0,
    );
    assert!(
        wet_road[0] > dry_road[0] + 40 && wet_road[2] > dry_road[2] + 40,
        "wet horizontal road must produce post-combiner GGX specular + cubemap reflection over dark asphalt (dry={dry_road:?}, wet={wet_road:?})"
    );

    // Vertical `WET_SURFACE` guardrail (normal = (0, -1, 0), z = 0 <= 0.75) MUST stay dry!
    let dry_rail = render_road(
        &mut engine,
        asphalt_sem,
        Vec3::new(0.0, -1.0, 0.0),
        true,
        0.0,
        0.0,
    );
    let wet_rail = render_road(
        &mut engine,
        asphalt_sem,
        Vec3::new(0.0, -1.0, 0.0),
        true,
        1.0,
        1.0,
    );
    assert_eq!(
        dry_rail, wet_rail,
        "vertical WET_SURFACE guardrail must stay completely unaffected by wetness/puddles"
    );

    // 3. Matte/satin CarPaint (roughness=0.55, clearcoat=0.0) stays dramatically softer than Chrome!
    let paint_px = render_road(
        &mut engine,
        SemanticMaterial {
            class: SurfaceClass::CarPaint,
            roughness: 0.55,
            metallic: 0.0,
            clearcoat: 0.0,
            flags: SurfaceFlags::RECEIVES_SHADOW,
            ..SemanticMaterial::default()
        },
        Vec3::new(0.0, 0.0, 1.0),
        true,
        0.0,
        0.0,
    );
    let chrome_px = render_road(
        &mut engine,
        SemanticMaterial {
            class: SurfaceClass::Chrome,
            roughness: 0.12,
            metallic: 0.95,
            clearcoat: 0.0,
            flags: SurfaceFlags::REFLECTIVE | SurfaceFlags::RECEIVES_SHADOW,
            ..SemanticMaterial::default()
        },
        Vec3::new(0.0, 0.0, 1.0),
        true,
        0.0,
        0.0,
    );
    assert!(
        chrome_px[2] > paint_px[2] + 35,
        "default satin CarPaint must stay non-mirror compared to Chrome (paint={paint_px:?}, chrome={chrome_px:?})"
    );

    // 4. Unlit IS_WATER & lit Glass reflect bright +Z sky cubemap!
    let water_px = render_road(
        &mut engine,
        SemanticMaterial {
            class: SurfaceClass::Water,
            roughness: 0.06,
            metallic: 0.0,
            clearcoat: 0.0,
            flags: SurfaceFlags::IS_WATER | SurfaceFlags::RECEIVES_SHADOW,
            ..SemanticMaterial::default()
        },
        Vec3::new(0.0, 0.0, 1.0),
        false,
        0.0,
        0.0,
    );
    let glass_px = render_road(
        &mut engine,
        SemanticMaterial {
            class: SurfaceClass::Glass,
            roughness: 0.08,
            metallic: 0.0,
            clearcoat: 0.0,
            flags: SurfaceFlags::REFRACTIVE_GLASS | SurfaceFlags::RECEIVES_SHADOW,
            ..SemanticMaterial::default()
        },
        Vec3::new(0.0, 0.0, 1.0),
        true,
        0.0,
        0.0,
    );
    assert!(
        water_px[2] > water_px[0] + 40,
        "unlit IS_WATER must reflect blue +Z sky cubemap, got {water_px:?}"
    );
    assert!(
        glass_px[2] > 60,
        "lit REFRACTIVE_GLASS must reflect cubemap, got {glass_px:?}"
    );

    // 4b. Classic lighting (`SHADING_MODE == 1u`) + `ReflectionQuality::High`: `IS_FOLIAGE` MUST
    //     suppress GGX specular while non-foliage glossy surfaces retain specular!
    {
        let render_classic_lit = |eng: &mut RenderEngine, flags: u32| -> [u8; 4] {
            let mut st = Draw3DState {
                is_rhw: false,
                has_diffuse: false,
                has_normal: true,
                lighting_enable: true,
                color_vertex: false,
                z_enable: true,
                z_write_enable: true,
                z_func: CompareFunc::LessEqual,
                cull_mode: CullMode::None,
                primitive: PrimitiveType::TriangleList,
                view_matrix: view_4x4,
                proj_matrix: dev_vp.proj_4x4,
                pixel_viewport: PixelViewport::full(128, 128),
                logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
                material: MaterialDesc {
                    diffuse: [1.0, 1.0, 1.0, 1.0],
                    ambient: [1.0, 1.0, 1.0, 1.0],
                    emissive: [0.0, 0.0, 0.0, 1.0],
                },
                semantic_material: SemanticMaterial {
                    class: SurfaceClass::Default,
                    roughness: 0.08,
                    metallic: 0.0,
                    clearcoat: 0.0,
                    flags,
                    ..SemanticMaterial::default()
                },
                ..Default::default()
            };
            st.lights[0] = night_spot;
            st.light_count = 1;
            st.stages[0].texture = dark_tex;
            st.stages[0].color_op = 4; // MODULATE
            st.stages[0].color_arg1 = 2;
            st.stages[0].color_arg2 = 0;

            let verts = quad_3d(
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                8.0,
                Vec3::new(0.0, 0.0, 1.0),
                [255; 4],
            );
            eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            eng.draw_3d(&st, &verts, None).unwrap();
            eng.present().unwrap();
            let fb = read_rgba(eng, ReadbackSource::Scene);
            px_rgba(&fb, 128, 64, 64)
        };
        let glossy_classic = render_classic_lit(&mut engine, SurfaceFlags::RECEIVES_SHADOW);
        let foliage_classic = render_classic_lit(
            &mut engine,
            SurfaceFlags::IS_FOLIAGE | SurfaceFlags::RECEIVES_SHADOW,
        );
        assert!(
            glossy_classic[0] > foliage_classic[0] + 60,
            "SHADING_MODE == 1u must suppress GGX specular on IS_FOLIAGE (glossy={glossy_classic:?}, foliage={foliage_classic:?})"
        );
    }

    // 4c. Active CSM shadows + `ReflectionQuality::High`: both unlit `IS_WATER` and lit
    //     `REFRACTIVE_GLASS` must attenuate cubemap IBL inside CSM shadow!
    {
        use openkor_render::{
            CsmCameraBasis, CsmCascadeCache, CsmPlanInput, ShadowDrawDesc, ShadowQuality,
        };
        engine.set_shadow_quality(ShadowQuality::Medium);
        let sun_dir = Vec3::new(0.0, 0.0, -1.0);
        let mut csm_cache = CsmCascadeCache::new();
        let csm_plan = csm_cache.plan_frame(&CsmPlanInput {
            quality: ShadowQuality::Medium,
            map_resolution: engine.effective_shadow_resolution(),
            camera: CsmCameraBasis {
                world_pos: Vec3::new(0.0, -12.0, 4.0),
                right: Vec3::new(1.0, 0.0, 0.0),
                forward: Vec3::new(0.0, 0.9487, -0.3162),
                up: Vec3::new(0.0, 0.3162, 0.9487),
                tan_half_x: 0.7,
                tan_half_y: 0.7,
            },
            light_dir: sun_dir,
            is_night: false,
            strength: 1.0,
            fog_end: 200.0,
        });
        // Opaque shadow caster covering `x in [-12, 0]`, `y in [-12, 12]` at `z = 6.0`.
        let occ_left = quad_3d(
            Vec3::new(-6.0, 0.0, 6.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            6.0,
            Vec3::new(0.0, 0.0, 1.0),
            [255; 4],
        );
        for &task in csm_plan.cascades.iter().take(csm_plan.active_cascades) {
            engine.begin_shadow_cascade(task.layer, &task.light_view_proj);
            engine.draw_shadow_3d(&ShadowDrawDesc::default(), &occ_left, None);
            engine.end_shadow_cascade();
        }
        engine.set_csm_shadow_uniforms(&csm_plan.uniforms);
        let sun_light = LightDesc {
            kind: LightType::Directional,
            direction: [0.0, 0.0, -1.0],
            diffuse: [0.8, 0.8, 0.8, 1.0],
            ..LightDesc::default()
        };
        let render_csm_refl = |eng: &mut RenderEngine,
                               sem: SemanticMaterial,
                               lighting_enable: bool|
         -> ([u8; 4], [u8; 4]) {
            let mut st = Draw3DState {
                is_rhw: false,
                has_diffuse: !lighting_enable,
                has_normal: true,
                lighting_enable,
                color_vertex: !lighting_enable,
                z_enable: true,
                z_write_enable: true,
                z_func: CompareFunc::LessEqual,
                cull_mode: CullMode::None,
                primitive: PrimitiveType::TriangleList,
                view_matrix: view_4x4,
                proj_matrix: dev_vp.proj_4x4,
                pixel_viewport: PixelViewport::full(128, 128),
                logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
                material: MaterialDesc {
                    diffuse: [1.0, 1.0, 1.0, 1.0],
                    ambient: [1.0, 1.0, 1.0, 1.0],
                    emissive: [0.0, 0.0, 0.0, 1.0],
                },
                semantic_material: sem,
                ..Default::default()
            };
            st.stages[0].texture = dark_tex;
            st.stages[0].color_op = 4; // MODULATE
            st.stages[0].color_arg1 = 2;
            st.stages[0].color_arg2 = 0;

            let verts = quad_3d(
                Vec3::ZERO,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                8.0,
                Vec3::new(0.0, 0.0, 1.0),
                [255; 4],
            );
            eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            if lighting_enable {
                eng.begin_clustered_view(&ClusteredViewDesc {
                    view_matrix: view_4x4,
                    proj_matrix: dev_vp.proj_4x4,
                    pixel_viewport: PixelViewport::full(128, 128),
                    near_z: 0.5,
                    far_z: 200.0,
                    sky_ambient: [0.05, 0.05, 0.06, 1.0],
                    ground_ambient: [0.03, 0.03, 0.04, 1.0],
                    hemi_up: [0.0, 0.0, 1.0],
                    directional_lights: &[sun_light],
                    local_lights: &[],
                });
            }
            eng.draw_3d(&st, &verts, None).unwrap();
            if lighting_enable {
                eng.end_clustered_view();
            }
            eng.present().unwrap();
            let fb = read_rgba(eng, ReadbackSource::Scene);
            // Left half (x = 32) is shadowed (`x_world < 0`), right half (x = 96) is sunlit (`x_world > 0`).
            (px_rgba(&fb, 128, 32, 64), px_rgba(&fb, 128, 96, 64))
        };
        let (w_sh, w_lit) = render_csm_refl(
            &mut engine,
            SemanticMaterial {
                class: SurfaceClass::Water,
                roughness: 0.06,
                metallic: 0.0,
                clearcoat: 0.0,
                flags: SurfaceFlags::IS_WATER | SurfaceFlags::RECEIVES_SHADOW,
                ..SemanticMaterial::default()
            },
            false,
        );
        let (g_sh, g_lit) = render_csm_refl(
            &mut engine,
            SemanticMaterial {
                class: SurfaceClass::Glass,
                roughness: 0.08,
                metallic: 0.0,
                clearcoat: 0.0,
                flags: SurfaceFlags::REFRACTIVE_GLASS | SurfaceFlags::RECEIVES_SHADOW,
                ..SemanticMaterial::default()
            },
            true,
        );
        assert!(
            w_sh[2] + 25 < w_lit[2],
            "unlit IS_WATER cubemap IBL must attenuate in CSM shadow (sh={w_sh:?}, lit={w_lit:?})"
        );
        assert!(
            g_sh[2] + 15 < g_lit[2] && g_sh[0] + 10 < g_lit[0],
            "lit REFRACTIVE_GLASS diffuse + cubemap IBL must attenuate in CSM shadow (sh={g_sh:?}, lit={g_lit:?})"
        );
        engine.set_shadow_quality(ShadowQuality::Off);
    }

    // 5. PuddleMask and Roughness debug views work BOTH at ReflectionQuality::High AND Off!
    for &qual in &[ReflectionQuality::High, ReflectionQuality::Off] {
        engine.set_reflection_quality(qual);
        engine.set_render_debug_view(RenderDebugView::Roughness);
        let r_dry = render_road(
            &mut engine,
            asphalt_sem,
            Vec3::new(0.0, 0.0, 1.0),
            true,
            0.0,
            0.0,
        );
        let r_wet = render_road(
            &mut engine,
            asphalt_sem,
            Vec3::new(0.0, 0.0, 1.0),
            true,
            1.0,
            1.0,
        );
        assert!(
            r_dry[0] > r_wet[0] + 40,
            "Roughness debug view at {qual:?} must show darker (smoother) wet road (dry={r_dry:?}, wet={r_wet:?})"
        );
        engine.set_render_debug_view(RenderDebugView::PuddleMask);
        let p_dry = render_road(
            &mut engine,
            asphalt_sem,
            Vec3::new(0.0, 0.0, 1.0),
            true,
            0.0,
            0.0,
        );
        let p_wet = render_road(
            &mut engine,
            asphalt_sem,
            Vec3::new(0.0, 0.0, 1.0),
            true,
            1.0,
            1.0,
        );
        assert_ne!(
            p_dry, p_wet,
            "PuddleMask debug view at {qual:?} must visualize wetness/puddles (dry={p_dry:?}, wet={p_wet:?})"
        );
    }

    // 6. ReflectionQuality::Off parity (debug Off): wetness=0 vs wetness=1 produces identical pixels!
    engine.set_render_debug_view(RenderDebugView::Off);
    engine.set_reflection_quality(ReflectionQuality::Off);
    assert_eq!(engine.env_probe_resolution(), 0);
    let off_dry = render_road(
        &mut engine,
        asphalt_sem,
        Vec3::new(0.0, 0.0, 1.0),
        true,
        0.0,
        0.0,
    );
    let off_wet = render_road(
        &mut engine,
        asphalt_sem,
        Vec3::new(0.0, 0.0, 1.0),
        true,
        1.0,
        1.0,
    );
    assert_eq!(
        off_dry, off_wet,
        "ReflectionQuality::Off must be byte-identical regardless of wetness/rain"
    );

    engine.destroy_texture(cutout_tex);
    engine.destroy_texture(dark_tex);
}

#[test]
fn phase5_desktop_prepass_depth_resolve_ssr_cab_msaa_and_debug_views() {
    use openkor_math::{Mat3x4, Vec3};
    use openkor_render::{
        ClusteredViewDesc, Draw2DBatchDesc, FilterMode, ForwardHemiViewDesc, LightDesc, LightType,
        MaterialDesc, Quad2DSource, ReflectionQuality, RenderDebugView, SemanticMaterial,
        SurfaceClass, SurfaceFlags, build_perspective_proj, env_probe_face_basis,
    };
    use openkor_scene::{PortalViewState, VisibilityCamera, build_d3d_camera_matrices};

    let make_tex = |eng: &mut RenderEngine, rgba: [u8; 4]| -> TextureId {
        let mut data = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            data.extend_from_slice(&rgba);
        }
        eng.upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 4,
                height: 4,
                pitch: 16,
                data: &data,
            }],
            TextureUploadDesc {
                format: PixelFormat::Rgba8,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap()
    };

    let quad_3d = |center: Vec3,
                   u_dir: Vec3,
                   v_dir: Vec3,
                   half_u: f32,
                   half_v: f32,
                   normal: Vec3,
                   color: [u8; 4]|
     -> [Vertex3D; 6] {
        let p00 = center - u_dir * half_u - v_dir * half_v;
        let p10 = center + u_dir * half_u - v_dir * half_v;
        let p11 = center + u_dir * half_u + v_dir * half_v;
        let p01 = center - u_dir * half_u + v_dir * half_v;
        let mk = |p: Vec3, uv: [f32; 2]| Vertex3D {
            pos: [p.x, p.y, p.z],
            normal: [normal.x, normal.y, normal.z],
            color,
            uv0: uv,
            uv1: uv,
        };
        [
            mk(p00, [0.0, 1.0]),
            mk(p10, [1.0, 1.0]),
            mk(p11, [1.0, 0.0]),
            mk(p00, [0.0, 1.0]),
            mk(p11, [1.0, 0.0]),
            mk(p01, [0.0, 0.0]),
        ]
    };

    // Camera at (0, -10, 2.2) looking forward (+Y) and slightly downward onto the wet road z=0.
    let cam_pos = Vec3::new(0.0, -10.0, 2.2);
    let cam_fwd = Vec3::new(0.0, 0.9701, -0.2425);
    let cam_right = Vec3::new(1.0, 0.0, 0.0);
    let cam_up = Vec3::new(0.0, 0.2425, 0.9701);
    let view_mat = Mat3x4::from_array([
        cam_right.x,
        cam_fwd.x,
        cam_up.x,
        cam_right.y,
        cam_fwd.y,
        cam_up.y,
        cam_right.z,
        cam_fwd.z,
        cam_up.z,
        -(cam_pos.x * cam_right.x + cam_pos.y * cam_right.y + cam_pos.z * cam_right.z),
        -(cam_pos.x * cam_fwd.x + cam_pos.y * cam_fwd.y + cam_pos.z * cam_fwd.z),
        -(cam_pos.x * cam_up.x + cam_pos.y * cam_up.y + cam_pos.z * cam_up.z),
    ]);
    let proj_mat = build_perspective_proj(1.4, 1.4, false, None);
    let cam = VisibilityCamera {
        view_mat,
        proj_mat,
        viewport_width: 128,
        viewport_height: 128,
        near_z: 0.5,
        far_z: 200.0,
        ..VisibilityCamera::default()
    };
    let root_view = PortalViewState::from_camera(&cam);
    let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, 128, 128]);
    let (view_4x4, _) = build_d3d_camera_matrices(&cam.view_mat, &cam.proj_mat, cam.near_z, None);
    let proj_4x4 = dev_vp.proj_4x4;

    let sun = LightDesc {
        kind: LightType::Directional,
        direction: [0.0, 0.3, -0.95],
        diffuse: [0.9, 0.9, 0.9, 1.0],
        ..LightDesc::default()
    };

    for &req_msaa in &[4u32, 2u32, 1u32] {
        let mut engine = new_test_engine_msaa(128, 128, req_msaa);
        let eff_msaa = engine.msaa_samples();

        // 1. Lazy Desktop-only target allocation lifecycle.
        assert!(!engine.desktop_ssr_active());
        assert!(!engine.has_ssr_targets());
        assert!(!engine.begin_prepass());

        engine.set_reflection_quality(ReflectionQuality::Medium);
        assert!(!engine.desktop_ssr_active());
        assert!(!engine.has_ssr_targets());
        assert!(!engine.begin_prepass());

        engine.set_reflection_quality(ReflectionQuality::High);
        assert!(engine.desktop_ssr_active());
        assert!(engine.has_ssr_targets());
        assert_eq!(engine.ssr_size(), Some((64, 64)));
        assert_eq!(engine.env_probe_resolution(), 128);
        assert!(engine.warmup_core_pipelines() > 0);

        // High <-> Ultra resizes SSR targets without tearing down cubemap (stays 128).
        engine.set_reflection_quality(ReflectionQuality::Ultra);
        assert_eq!(engine.ssr_size(), Some((128, 128)));
        assert_eq!(engine.env_probe_resolution(), 128);
        engine.set_reflection_quality(ReflectionQuality::High);
        assert_eq!(engine.ssr_size(), Some((64, 64)));

        // Populate EnvProbe cubemap with solid cyan-blue sky (`[0.10, 0.45, 0.95]`).
        for face in 0..6u8 {
            let _ = env_probe_face_basis(usize::from(face));
            engine.begin_env_probe_face(face, [0.10, 0.45, 0.95, 1.0]);
            engine.end_env_probe_face();
        }
        engine.flush();

        let dark_asphalt_tex = make_tex(&mut engine, [45, 45, 48, 255]);
        let pillar_red_tex = make_tex(&mut engine, [255, 24, 20, 255]);
        let matte_curb_tex = make_tex(&mut engine, [55, 58, 52, 255]);
        let chrome_tex = make_tex(&mut engine, [220, 220, 225, 255]);
        let wall_green_tex = make_tex(&mut engine, [20, 180, 35, 255]);
        let blended_edge_tex = make_tex(&mut engine, [180, 160, 40, 140]);
        let glass_tex = make_tex(&mut engine, [40, 220, 230, 128]);
        let glow_tex = make_tex(&mut engine, [240, 120, 20, 180]);

        let base_3d = |tex: TextureId, sem: SemanticMaterial| -> Draw3DState {
            let mut st = Draw3DState {
                is_rhw: false,
                has_diffuse: false,
                has_normal: true,
                lighting_enable: true,
                color_vertex: false,
                z_enable: true,
                z_write_enable: true,
                z_func: CompareFunc::LessEqual,
                cull_mode: CullMode::None,
                primitive: PrimitiveType::TriangleList,
                view_matrix: view_4x4,
                proj_matrix: proj_4x4,
                pixel_viewport: PixelViewport::full(128, 128),
                logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
                material: MaterialDesc {
                    diffuse: [1.0, 1.0, 1.0, 1.0],
                    ambient: [1.0, 1.0, 1.0, 1.0],
                    emissive: [0.0, 0.0, 0.0, 1.0],
                },
                semantic_material: sem,
                ..Default::default()
            };
            st.stages[0].texture = tex;
            st.stages[0].color_op = 4; // MODULATE
            st.stages[0].color_arg1 = 2;
            st.stages[0].color_arg2 = 0;
            st.stages[0].alpha_op = 2; // SELECTARG1
            st.stages[0].alpha_arg1 = 2;
            st
        };

        let road_sem = SemanticMaterial {
            class: SurfaceClass::Asphalt,
            roughness: 0.25,
            metallic: 0.0,
            clearcoat: 0.0,
            flags: SurfaceFlags::WET_SURFACE | SurfaceFlags::RECEIVES_SHADOW,
            ..SemanticMaterial::default()
        };
        let matte_sem = SemanticMaterial {
            class: SurfaceClass::Terrain,
            roughness: 0.92,
            metallic: 0.0,
            clearcoat: 0.0,
            flags: SurfaceFlags::RECEIVES_SHADOW,
            ..SemanticMaterial::default()
        };
        let chrome_sem = SemanticMaterial {
            class: SurfaceClass::Chrome,
            roughness: 0.08,
            metallic: 1.0,
            clearcoat: 0.0,
            flags: SurfaceFlags::REFLECTIVE | SurfaceFlags::RECEIVES_SHADOW,
            ..SemanticMaterial::default()
        };

        // Geometry:
        // - Wet road (`x in [-1.8, 11.8]`, `y in [-8, 12]`, `z = 0`): right side (`x > 2`) open to sky,
        //   center (`x in [-1.8, 2]`, `y = 2.5`) directly in front of bright red emissive pillar!
        let road_verts = quad_3d(
            Vec3::new(5.0, 2.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            6.8,
            10.0,
            Vec3::new(0.0, 0.0, 1.0),
            [255; 4],
        );
        // - Tall bright red emissive pillar standing on road at `(0, 4.5, z in [0, 5])`
        let mut pillar_st = base_3d(pillar_red_tex, matte_sem);
        pillar_st.material.emissive = [1.4, 0.05, 0.02, 1.0];
        let pillar_verts = quad_3d(
            Vec3::new(0.0, 4.5, 2.5),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.6,
            2.5,
            Vec3::new(0.0, -1.0, 0.0),
            [255; 4],
        );
        // - Matte curb immediately left of road (`x in [-9.8, -1.8]`, `y in [-8, 12]`, `z = 0.05`)
        let curb_verts = quad_3d(
            Vec3::new(-5.8, 2.0, 0.05),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            4.0,
            10.0,
            Vec3::new(0.0, 0.0, 1.0),
            [255; 4],
        );
        // - Metallic Chrome panel on upper-right (`x = 4.2, y = 4.0, z = 2.2`) facing camera
        let chrome_verts = quad_3d(
            Vec3::new(4.2, 4.0, 2.2),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.4,
            1.2,
            Vec3::new(0.0, -1.0, 0.0),
            [255; 4],
        );
        // - Opaque green wall behind a blended Z-writer on upper-left (`x = -4.2, y = 5.0, z = 2.2`)
        let wall_verts = quad_3d(
            Vec3::new(-4.2, 5.0, 2.2),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.6,
            1.2,
            Vec3::new(0.0, -1.0, 0.0),
            [255; 4],
        );
        let mut blended_z_st = base_3d(blended_edge_tex, matte_sem);
        blended_z_st.alpha_blend_enable = true;
        blended_z_st.src_blend = BlendFactor::SrcAlpha;
        blended_z_st.dst_blend = BlendFactor::InvSrcAlpha;
        blended_z_st.z_write_enable = true;
        let blended_z_verts = quad_3d(
            Vec3::new(-4.2, 4.2, 2.2),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.2,
            0.9,
            Vec3::new(0.0, -1.0, 0.0),
            [255; 4],
        );
        // - Blended Z-writer (fence/bush) standing directly over the wet road in front of the
        //   red pillar at `(2.4, -2.5, 0.35)` -> projects near `(88, 92)` on screen so both 1x
        //   and 4x MSAA verify zero puddle reflection bleeds across Pass 7 blended Z-writers!
        let mut road_bush_st = base_3d(wall_green_tex, matte_sem);
        road_bush_st.alpha_blend_enable = true;
        road_bush_st.src_blend = BlendFactor::SrcAlpha;
        road_bush_st.dst_blend = BlendFactor::InvSrcAlpha;
        road_bush_st.z_write_enable = true;
        let road_bush_verts = quad_3d(
            Vec3::new(2.4, -2.5, 0.35),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            0.85,
            0.55,
            Vec3::new(0.0, -1.0, 0.0),
            [255; 4],
        );

        let road_st = base_3d(dark_asphalt_tex, road_sem);
        let curb_st = base_3d(matte_curb_tex, matte_sem);
        let chrome_st = base_3d(chrome_tex, chrome_sem);
        let wall_st = base_3d(wall_green_tex, matte_sem);

        let render_full_ssr_frame = |eng: &mut RenderEngine,
                                     debug_view: RenderDebugView,
                                     with_post_and_cab: bool,
                                     mid_flush: bool,
                                     heavy_fog: bool|
         -> Vec<u8> {
            eng.set_render_debug_view(debug_view);
            eng.set_surface_wetness(1.0, 0.0, 1.0);
            eng.set_primary_camera_matrices(&view_4x4, &proj_4x4);

            let mut road_draw = road_st.clone();
            if heavy_fog {
                road_draw.fog_enable = true;
                road_draw.fog_mode = 3; // LINEAR
                road_draw.fog_start = 1.0;
                road_draw.fog_end = 2.0;
                road_draw.fog_color = [0.25, 0.25, 0.25, 1.0];
            }

            // Pass 3: Desktop Prepass (strictly non-blended Z-writers; blended_z_st is ignored!).
            assert!(eng.begin_prepass());
            eng.draw_3d(&road_draw, &road_verts, None).unwrap();
            eng.draw_3d(&pillar_st, &pillar_verts, None).unwrap();
            eng.draw_3d(&curb_st, &curb_verts, None).unwrap();
            eng.draw_3d(&chrome_st, &chrome_verts, None).unwrap();
            eng.draw_3d(&wall_st, &wall_verts, None).unwrap();
            // Blended Z-writers passed to Prepass MUST be silently filtered out (zero sky halo!).
            eng.draw_3d(&blended_z_st, &blended_z_verts, None).unwrap();
            eng.draw_3d(&road_bush_st, &road_bush_verts, None).unwrap();
            if mid_flush {
                // Exercise mid-frame flush immediately before `end_prepass()` (no trailing draws).
                eng.flush();
            }
            eng.end_prepass();

            // Pass 5: Color-only clear to bright magenta sky (to expose any sky-halo bug immediately!).
            eng.clear(ClearFlags::COLOR, [0.95, 0.15, 0.95, 1.0], 1.0, None);
            eng.begin_clustered_view(&ClusteredViewDesc {
                view_matrix: view_4x4,
                proj_matrix: proj_4x4,
                pixel_viewport: PixelViewport::full(128, 128),
                near_z: 0.5,
                far_z: 200.0,
                sky_ambient: [0.22, 0.24, 0.28, 1.0],
                ground_ambient: [0.12, 0.12, 0.14, 1.0],
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &[sun],
                local_lights: &[],
            });
            eng.draw_3d(&road_draw, &road_verts, None).unwrap();
            eng.draw_3d(&pillar_st, &pillar_verts, None).unwrap();
            eng.draw_3d(&curb_st, &curb_verts, None).unwrap();
            eng.draw_3d(&chrome_st, &chrome_verts, None).unwrap();
            eng.draw_3d(&wall_st, &wall_verts, None).unwrap();

            // Pass 6: SSR raymarch + bilateral composite onto scene_hdr.
            eng.execute_ssr_pass();

            if with_post_and_cab {
                // Pass 7: PostSsr1x (1x MSAA) — blended Z-writers (both 1x and 4x MSAA so wet-road
                // normals behind them never bleed puddle reflections!), soft transparent, side mirror + bezel.
                eng.begin_post_ssr_scene_pass();
                eng.draw_3d(&blended_z_st, &blended_z_verts, None).unwrap();
                eng.draw_3d(&road_bush_st, &road_bush_verts, None).unwrap();
                eng.end_clustered_view();

                // Scissored side mirror at top-left `[2..26, 2..22]` + 2D bezel (`ui_2d_hdr_1x`).
                let mirror_rect = ScissorRect {
                    x: 2,
                    y: 2,
                    width: 24,
                    height: 20,
                };
                eng.clear(
                    ClearFlags::COLOR_AND_DEPTH,
                    [0.05, 0.35, 0.15, 1.0],
                    1.0,
                    Some(mirror_rect),
                );
                let bezel_quad = [
                    Vertex2D::new(
                        [0.0, 0.0],
                        [0.0, 0.0],
                        [255, 255, 0, 255],
                        [0.0, 0.0, 1.0, 1.0],
                    ),
                    Vertex2D::new(
                        [24.0, 0.0],
                        [1.0, 0.0],
                        [255, 255, 0, 255],
                        [0.0, 0.0, 1.0, 1.0],
                    ),
                    Vertex2D::new(
                        [24.0, 2.0],
                        [1.0, 1.0],
                        [255, 255, 0, 255],
                        [0.0, 0.0, 1.0, 1.0],
                    ),
                    Vertex2D::new(
                        [0.0, 0.0],
                        [0.0, 0.0],
                        [255, 255, 0, 255],
                        [0.0, 0.0, 1.0, 1.0],
                    ),
                    Vertex2D::new(
                        [24.0, 2.0],
                        [1.0, 1.0],
                        [255, 255, 0, 255],
                        [0.0, 0.0, 1.0, 1.0],
                    ),
                    Vertex2D::new(
                        [0.0, 2.0],
                        [0.0, 1.0],
                        [255, 255, 0, 255],
                        [0.0, 0.0, 1.0, 1.0],
                    ),
                ];
                eng.draw_2d_quads(
                    &Draw2DBatchDesc {
                        source: Quad2DSource::Solid,
                        filter: FilterMode::Nearest,
                        color_key: false,
                        sharp_2d: false,
                        output_box: mirror_rect,
                        logical_width: 24,
                        logical_height: 20,
                    },
                    &bezel_quad,
                );
                eng.end_post_ssr_scene_pass();

                // Pass 8: CabMsaa + CabComposite (at msaa > 1; at 1x stays in PostSsr1x).
                let in_cab_msaa = eng.begin_cab_msaa_pass();
                if !in_cab_msaa {
                    eng.begin_post_ssr_scene_pass();
                }
                eng.begin_forward_hemi_view(&ForwardHemiViewDesc {
                    sky_ambient: [0.3, 0.3, 0.3, 1.0],
                    ground_ambient: [0.2, 0.2, 0.2, 1.0],
                    hemi_up: [0.0, 0.0, 1.0],
                    directional_lights: &[sun],
                    local_lights: &[],
                });
                // Diagonal opaque cab triangle in bottom-right corner (`x in [96..126], y in [96..126]`).
                let mut cab_st = base_rhw_state(128, 128);
                cab_st.z_enable = true;
                cab_st.z_write_enable = true;
                cab_st.z_func = CompareFunc::LessEqual;
                cab_st.primitive = PrimitiveType::TriangleList;
                let cab_tri = [
                    Vertex3D {
                        pos: [96.0, 126.0, 0.2],
                        color: [240, 240, 240, 255],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [126.0, 96.0, 0.2],
                        color: [240, 240, 240, 255],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [126.0, 126.0, 0.2],
                        color: [240, 240, 240, 255],
                        ..Default::default()
                    },
                ];
                eng.draw_3d(&cab_st, &cab_tri, None).unwrap();

                // Translucent cab glass strip (`SrcAlpha/InvSrcAlpha`, `[40..56, 4..18]`).
                let mut cab_glass = cab_st.clone();
                cab_glass.alpha_blend_enable = true;
                cab_glass.src_blend = BlendFactor::SrcAlpha;
                cab_glass.dst_blend = BlendFactor::InvSrcAlpha;
                cab_glass.z_write_enable = false;
                cab_glass.stages[0].texture = glass_tex;
                cab_glass.stages[0].color_op = 2; // SELECTARG1
                cab_glass.stages[0].color_arg1 = 2; // TEXTURE
                cab_glass.stages[0].alpha_op = 2;
                cab_glass.stages[0].alpha_arg1 = 2;
                let glass_quad = [
                    Vertex3D {
                        pos: [40.0, 4.0, 0.15],
                        uv0: [0.0, 0.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [56.0, 4.0, 0.15],
                        uv0: [1.0, 0.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [56.0, 18.0, 0.15],
                        uv0: [1.0, 1.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [40.0, 4.0, 0.15],
                        uv0: [0.0, 0.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [56.0, 18.0, 0.15],
                        uv0: [1.0, 1.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [40.0, 18.0, 0.15],
                        uv0: [0.0, 1.0],
                        ..Default::default()
                    },
                ];
                eng.draw_3d(&cab_glass, &glass_quad, None).unwrap();

                // Additive cab glow (`SrcAlpha/One`, `[62..78, 4..18]`): must NOT darken sky behind it!
                let mut cab_glow = cab_glass.clone();
                cab_glow.dst_blend = BlendFactor::One;
                cab_glow.stages[0].texture = glow_tex;
                let glow_quad = [
                    Vertex3D {
                        pos: [62.0, 4.0, 0.15],
                        uv0: [0.0, 0.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [78.0, 4.0, 0.15],
                        uv0: [1.0, 0.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [78.0, 18.0, 0.15],
                        uv0: [1.0, 1.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [62.0, 4.0, 0.15],
                        uv0: [0.0, 0.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [78.0, 18.0, 0.15],
                        uv0: [1.0, 1.0],
                        ..Default::default()
                    },
                    Vertex3D {
                        pos: [62.0, 18.0, 0.15],
                        uv0: [0.0, 1.0],
                        ..Default::default()
                    },
                ];
                eng.draw_3d(&cab_glow, &glow_quad, None).unwrap();
                eng.end_forward_hemi_view();
                if mid_flush {
                    // Exercise mid-frame flush immediately before `end_cab_msaa_pass()` (no trailing draws).
                    eng.flush();
                }
                if in_cab_msaa {
                    eng.end_cab_msaa_pass();
                } else {
                    eng.end_post_ssr_scene_pass();
                }
            } else {
                eng.end_clustered_view();
            }

            eng.present().unwrap();
            read_rgba(eng, ReadbackSource::Scene)
        };

        // 2. Normal SSR frame (frame 0 + frame 1 to exercise temporal ping-pong reprojection too).
        let _fb0 = render_full_ssr_frame(&mut engine, RenderDebugView::Off, true, false, false);
        let fb = render_full_ssr_frame(&mut engine, RenderDebugView::Off, true, false, false);

        let flush_stats = engine.last_flush_stats();
        assert_eq!(
            flush_stats.msaa_seed_blits, 0,
            "msaa={eff_msaa}: Desktop SSR pipeline must incur zero MSAA seed blits"
        );
        let labels: Vec<&str> = engine
            .last_pass_timings()
            .iter()
            .map(|s| s.label.as_str())
            .collect();
        assert!(
            labels.contains(&"Prepass") && labels.contains(&"SSR") && labels.contains(&"PostSsr1x"),
            "msaa={eff_msaa}: expected Prepass/SSR/PostSsr1x timings, got {labels:?}"
        );
        assert_eq!(
            labels.iter().filter(|&&l| l == "SSR").count(),
            1,
            "SSR + SSRComposite must aggregate into one profiler row: {labels:?}"
        );
        if eff_msaa > 1 {
            assert!(
                labels.contains(&"DepthResolve") && labels.contains(&"Cab3D"),
                "msaa={eff_msaa}: expected DepthResolve and Cab3D timings, got {labels:?}"
            );
        } else {
            assert!(
                !labels.contains(&"DepthResolve"),
                "1x MSAA must skip DepthResolve completely: {labels:?}"
            );
        }

        // Verify wet-road reflection in front of the red pillar vs open-sky cubemap fallback!
        // Pillar base at `(0, 4.5, 0)` projects near `y = 56`, so `y = 72` lies on wet road right
        // in front of the pillar (reflected ray hits the pillar face at `z ~ 2.3 m`).
        let refl_pillar = px_rgba(&fb, 128, 64, 72);
        let refl_sky = px_rgba(&fb, 128, 102, 72);
        assert!(
            refl_pillar[0] > refl_pillar[2] + 25 && refl_pillar[0] > refl_sky[0] + 20,
            "msaa={eff_msaa}: wet road in front of red pillar must show red SSR reflection (pillar={refl_pillar:?}, sky={refl_sky:?})"
        );
        assert!(
            refl_sky[2] > refl_sky[0] + 15,
            "msaa={eff_msaa}: open wet road without on-screen occluder must fall back seamlessly to blue EnvProbe cubemap ({refl_sky:?})"
        );

        // Matte curb next to wet road must have ZERO red SSR bleed!
        let curb_px = px_rgba(&fb, 128, 18, 72);
        assert!(
            curb_px[0] <= curb_px[1] + 12 && curb_px[2] <= curb_px[1] + 12,
            "msaa={eff_msaa}: matte curb must not receive SSR reflection bleed ({curb_px:?})"
        );

        // Metallic Chrome panel on upper-right must retain strong blue EnvProbe cubemap IBL!
        let chrome_px = px_rgba(&fb, 128, 92, 42);
        assert!(
            chrome_px[2] > 100 && chrome_px[2] > chrome_px[0] + 20,
            "msaa={eff_msaa}: metallic Chrome must retain full Phase 5.1 cubemap IBL ({chrome_px:?})"
        );

        // Blended Z-writer in front of green opaque wall (`x ~ 38, y ~ 42`): MUST show green/yellow blend,
        // NOT magenta sky halo (bright blue channel would prove Pass 5 rejected the green wall!).
        let wall_blend_px = px_rgba(&fb, 128, 38, 42);
        assert!(
            wall_blend_px[1] > wall_blend_px[2] + 40,
            "msaa={eff_msaa}: blended Z-writer over green wall must not cause magenta sky halo ({wall_blend_px:?})"
        );
        // Blended Z-writer bush/fence standing directly over the wet road (`x ~ 92, y ~ 64`) MUST remain
        // cleanly green with ZERO wet-road blue/red puddle reflection bleed on BOTH 1x and 4x MSAA!
        let bush_px = px_rgba(&fb, 128, 92, 64);
        assert!(
            bush_px[1] > bush_px[0] + 45 && bush_px[1] > bush_px[2] + 45,
            "msaa={eff_msaa}: blended Z-writer over wet road must not receive SSR puddle reflection ({bush_px:?})"
        );

        // PostSsr1x side mirror + yellow 2D bezel at top-left.
        let bezel_px = px_rgba(&fb, 128, 12, 3);
        let mirror_px = px_rgba(&fb, 128, 12, 12);
        assert!(
            bezel_px[0] > 200 && bezel_px[1] > 200 && bezel_px[2] < 30,
            "msaa={eff_msaa}: PostSsr1x 2D mirror bezel must render yellow ({bezel_px:?})"
        );
        assert!(
            mirror_px[1] > mirror_px[0] + 30 && mirror_px[1] > mirror_px[2] + 15,
            "msaa={eff_msaa}: PostSsr1x scissored mirror clear must render green ({mirror_px:?})"
        );

        // Cab additive glow over bright magenta sky (`x=70, y=10`): sky blue channel (~242) must NOT be darkened!
        let sky_ref = px_rgba(&fb, 128, 90, 10);
        let glow_px = px_rgba(&fb, 128, 70, 10);
        assert!(
            glow_px[2] + 5 >= sky_ref[2] && glow_px[1] > sky_ref[1] + 25,
            "msaa={eff_msaa}: additive cab glow must preserve sky blue without darkening (sky={sky_ref:?}, glow={glow_px:?})"
        );

        // Cab translucent cyan glass over magenta sky (`x=48, y=10`): green increases while red drops.
        let glass_px = px_rgba(&fb, 128, 48, 10);
        assert!(
            glass_px[1] > sky_ref[1] + 40 && glass_px[0] + 30 < sky_ref[0],
            "msaa={eff_msaa}: translucent cab glass must blend cleanly over sky (sky={sky_ref:?}, glass={glass_px:?})"
        );

        // At 4x MSAA, diagonal cab edge (`x+y == 222` passes through centers of `(i, 221 - i)`)
        // must contain anti-aliased intermediate pixels.
        if eff_msaa > 1 {
            let mut has_aa_edge = false;
            for i in 102..120u32 {
                let p = px_rgba(&fb, 128, i, 221 - i);
                if p[1] > 60 && p[1] < 220 {
                    has_aa_edge = true;
                    break;
                }
            }
            assert!(
                has_aa_edge,
                "4x MSAA CabMsaa diagonal edge must exhibit multi-sample anti-aliasing"
            );
        }

        // 2b. Mid-frame flush right before `end_prepass()` and `end_cab_msaa_pass()` must still
        //     resolve `normal_rough_msaa -> normal_rough_1x` and `scene_hdr_msaa -> cab_1x` cleanly!
        let fb_flush = render_full_ssr_frame(&mut engine, RenderDebugView::Off, true, true, false);
        let flush_pillar = px_rgba(&fb_flush, 128, 64, 72);
        let flush_cab = px_rgba(&fb_flush, 128, 120, 120);
        assert!(
            flush_pillar[0] > flush_pillar[2] + 25,
            "msaa={eff_msaa}: mid-frame flush before end_prepass must preserve red SSR reflection ({flush_pillar:?})"
        );
        assert!(
            flush_cab[0] > 180 && flush_cab[1] > 180 && flush_cab[2] > 180,
            "msaa={eff_msaa}: mid-frame flush before end_cab_msaa_pass must still composite 3D cab ({flush_cab:?})"
        );

        // 2c. Heavy rain fog (`fog_factor == 0`) must attenuate SSR to zero so wet roads never glow
        //     brighter than uniform grey horizon fog!
        engine.invalidate_ssr_history();
        let fb_fog = render_full_ssr_frame(&mut engine, RenderDebugView::Off, false, false, true);
        let fog_pillar = px_rgba(&fb_fog, 128, 64, 72);
        let fog_sky = px_rgba(&fb_fog, 128, 102, 72);
        assert!(
            (fog_pillar[0] as i32 - fog_pillar[1] as i32).abs() <= 4
                && (fog_pillar[2] as i32 - fog_pillar[1] as i32).abs() <= 4
                && (fog_sky[2] as i32 - fog_sky[0] as i32).abs() <= 4,
            "msaa={eff_msaa}: full distance fog must suppress additive SSR glow (pillar={fog_pillar:?}, sky={fog_sky:?})"
        );
        engine.invalidate_ssr_history();

        // 3. F11 Debug views: Normals, SSRConfidence, and Pass-5 PuddleMask bypass.
        let fb_norm =
            render_full_ssr_frame(&mut engine, RenderDebugView::Normals, false, false, false);
        let norm_road = px_rgba(&fb_norm, 128, 64, 96);
        let norm_sky = px_rgba(&fb_norm, 128, 90, 10);
        // Upward Z-up normal (0, 0, 1) -> RGB (0.5, 0.5, 1.0) in linear -> ~[186, 186, 252] sRGB!
        assert!(
            norm_road[2] > 235 && (norm_road[0] as i32 - norm_road[1] as i32).abs() < 20,
            "msaa={eff_msaa}: Normals view on upward road must encode +Z blue ({norm_road:?})"
        );
        assert!(
            norm_sky[0] > 200 && norm_sky[2] > 200 && norm_sky[1] < 80,
            "msaa={eff_msaa}: Normals view must preserve magenta sky where nr.w == 0 ({norm_sky:?})"
        );

        let fb_conf = render_full_ssr_frame(
            &mut engine,
            RenderDebugView::SSRConfidence,
            false,
            false,
            false,
        );
        let conf_hit = px_rgba(&fb_conf, 128, 64, 72);
        let conf_miss = px_rgba(&fb_conf, 128, 102, 72);
        let conf_matte = px_rgba(&fb_conf, 128, 18, 72);
        assert!(
            conf_hit[0] > conf_miss[0] + 40 || conf_hit[1] > conf_miss[1] + 40,
            "msaa={eff_msaa}: SSRConfidence must highlight pillar hit warmer than sky fallback (hit={conf_hit:?}, miss={conf_miss:?})"
        );
        assert!(
            conf_miss[2] > conf_matte[2] + 30,
            "msaa={eff_msaa}: SSRConfidence must distinguish cubemap-fallback wet road from dimmed non-SSR matte curb (miss={conf_miss:?}, matte={conf_matte:?})"
        );

        // Pass-5 debug view (Roughness) must NOT be washed out by Pass 6b SSR composite.
        let fb_rough =
            render_full_ssr_frame(&mut engine, RenderDebugView::Roughness, false, false, false);
        let rough_road = px_rgba(&fb_rough, 128, 64, 72);
        let rough_curb = px_rgba(&fb_rough, 128, 18, 72);
        assert!(
            rough_curb[0] > rough_road[0] + 40,
            "msaa={eff_msaa}: Pass-5 Roughness debug view must stay intact under active SSR (road={rough_road:?}, curb={rough_curb:?})"
        );

        // 3b. Dry-day fast path (0 GPU SSR passes), wet->dry->wet history reset, and odd-size Hi-Z.
        let render_custom_ssr = |eng: &mut RenderEngine,
                                 w: u32,
                                 h: u32,
                                 wetness: f32,
                                 debug_view: RenderDebugView,
                                 draw_pillar: bool|
         -> Vec<u8> {
            let mut r_st = road_st.clone();
            let mut p_st = pillar_st.clone();
            let pv = PixelViewport::full(w, h);
            let lv = LogicalViewport::new(0.0, 0.0, w as f32, h as f32);
            r_st.pixel_viewport = pv;
            r_st.logical_viewport = lv;
            p_st.pixel_viewport = pv;
            p_st.logical_viewport = lv;
            eng.set_render_debug_view(debug_view);
            eng.set_surface_wetness(wetness, 0.0, 1.0);
            eng.set_primary_camera_matrices(&view_4x4, &proj_4x4);
            assert!(eng.begin_prepass());
            eng.draw_3d(&r_st, &road_verts, None).unwrap();
            if draw_pillar {
                eng.draw_3d(&p_st, &pillar_verts, None).unwrap();
            }
            eng.end_prepass();
            eng.clear(ClearFlags::COLOR, [0.95, 0.15, 0.95, 1.0], 1.0, None);
            eng.begin_clustered_view(&ClusteredViewDesc {
                view_matrix: view_4x4,
                proj_matrix: proj_4x4,
                pixel_viewport: pv,
                near_z: 0.5,
                far_z: 200.0,
                sky_ambient: [0.22, 0.24, 0.28, 1.0],
                ground_ambient: [0.12, 0.12, 0.14, 1.0],
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &[sun],
                local_lights: &[],
            });
            eng.draw_3d(&r_st, &road_verts, None).unwrap();
            if draw_pillar {
                eng.draw_3d(&p_st, &pillar_verts, None).unwrap();
            }
            eng.execute_ssr_pass();
            eng.end_clustered_view();
            eng.present().unwrap();
            read_rgba(eng, ReadbackSource::Scene)
        };

        // Prime wet SSR history with the red pillar, then switch to dry (`wetness = 0.0`).
        let _ = render_custom_ssr(&mut engine, 128, 128, 1.0, RenderDebugView::Off, true);
        let fb_dry = render_custom_ssr(&mut engine, 128, 128, 0.0, RenderDebugView::Off, true);
        let dry_road = px_rgba(&fb_dry, 128, 64, 72);
        assert!(
            dry_road[0] <= dry_road[1] + 15,
            "msaa={eff_msaa}: dry frame must skip SSR reflection on road ({dry_road:?})"
        );
        let ssr_dry_row = engine
            .last_pass_timings()
            .iter()
            .find(|p| p.label == "SSR")
            .expect("dry frame must preserve SSR PassProfiler row");
        assert_eq!(
            ssr_dry_row.cpu_ms, 0.0,
            "msaa={eff_msaa}: dry-day SSR fast path must skip GPU encoding ({ssr_dry_row:?})"
        );

        // Dry-day SSRConfidence must still render dimmed matte background (not stale wet hits).
        let fb_dry_conf = render_custom_ssr(
            &mut engine,
            128,
            128,
            0.0,
            RenderDebugView::SSRConfidence,
            true,
        );
        let dry_conf_road = px_rgba(&fb_dry_conf, 128, 64, 72);
        assert!(
            dry_conf_road[0] < 90 && dry_conf_road[1] < 110,
            "msaa={eff_msaa}: dry SSRConfidence must show dimmed non-SSR background ({dry_conf_road:?})"
        );

        // Returning to wet without the pillar must NOT ghost stale red pillar history across dry frames.
        let fb_wet_again =
            render_custom_ssr(&mut engine, 128, 128, 1.0, RenderDebugView::Off, false);
        let wet_again_road = px_rgba(&fb_wet_again, 128, 64, 72);
        assert!(
            wet_again_road[2] > wet_again_road[0] + 10,
            "msaa={eff_msaa}: wet->dry->wet must reset SSR history without stale red ghost ({wet_again_road:?})"
        );

        // Odd-dimension render target (`129x65`) exercises `depth_hiz` / `depth_hiz_mip` odd borders.
        engine.resize(129, 65);
        let fb_odd = render_custom_ssr(&mut engine, 129, 65, 1.0, RenderDebugView::Off, true);
        let odd_refl = px_rgba(&fb_odd, 129, 64, 37);
        assert!(
            odd_refl[0] > odd_refl[2] + 20,
            "msaa={eff_msaa}: odd-dimension 129x65 Hi-Z SSR must reflect red pillar cleanly ({odd_refl:?})"
        );
        engine.resize(128, 128);

        // 4. Invalidate history + teardown back to Medium/Off (single-pass TBDR restored).
        engine.invalidate_ssr_history();
        engine.set_render_debug_view(RenderDebugView::Off);
        engine.set_reflection_quality(ReflectionQuality::Medium);
        assert!(!engine.desktop_ssr_active());
        assert!(!engine.has_ssr_targets());
        assert!(!engine.begin_prepass());

        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.3, 1.0], 1.0, None);
        engine.draw_3d(&road_st, &road_verts, None).unwrap();
        engine.present().unwrap();
        let tbdr_stats = engine.last_flush_stats();
        assert_eq!(tbdr_stats.scene_passes, 1);
        assert_eq!(tbdr_stats.msaa_seed_blits, 0);

        engine.set_reflection_quality(ReflectionQuality::Off);
        assert!(!engine.has_ssr_targets());
        assert_eq!(engine.env_probe_resolution(), 0);
    }
}

#[test]
fn phase6_bloom_halo_energy_conservation_debug_suppression_and_teardown() {
    let mut engine = new_test_engine(128, 128);
    assert!(!engine.bloom_enabled());
    assert!(!engine.has_bloom_targets());

    let id = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    let near_z = 1.0_f32;
    let far_z = 100.0_f32;
    let q = far_z / (far_z - near_z);
    let proj = [
        1.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0, //
    ];
    let quad = [
        Vertex3D::new(
            [-1.2, -1.2, 10.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [1.2, -1.2, 10.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-1.2, 1.2, 10.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [1.2, 1.2, 10.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    let mk_state = |emissive: [f32; 4], diffuse: [f32; 4]| {
        let mut st = Draw3DState {
            primitive: PrimitiveType::TriangleStrip,
            is_rhw: false,
            has_normal: true,
            pixel_viewport: PixelViewport::full(128, 128),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
            view_matrix: id,
            proj_matrix: proj,
            cull_mode: CullMode::None,
            z_enable: true,
            z_write_enable: true,
            lighting_enable: true,
            color_vertex: false,
            global_ambient: [0.0, 0.0, 0.0, 1.0],
            material: MaterialDesc {
                diffuse,
                ambient: [0.0; 4],
                emissive,
            },
            ..Default::default()
        };
        st.stages[0].color_op = 2;
        st.stages[0].color_arg1 = 0;
        st.stages[1].color_op = 1;
        st
    };

    let emissive_st = mk_state([6.0, 2.0, 0.4, 1.0], [0.0, 0.0, 0.0, 1.0]);
    let mut diffuse_st = mk_state([0.0, 0.0, 0.0, 1.0], [0.6, 0.6, 0.6, 1.0]);
    diffuse_st.light_count = 1;
    diffuse_st.lights[0] = LightDesc {
        kind: LightType::Directional,
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0],
        diffuse: [1.0, 1.0, 1.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 0.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        ..LightDesc::default()
    };

    // 1. Baseline with Bloom OFF: neighbor outside center quad stays pure black.
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&emissive_st, &quad, None).unwrap();
    engine.present().unwrap();
    let baseline = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(px_rgba(&baseline, 128, 80, 64), [0, 0, 0, 255]);
    assert!(
        engine
            .last_pass_timings()
            .iter()
            .all(|p| p.label != "Bloom"),
        "Bloom pass must not run when disabled"
    );

    // 2. Enable Bloom: emissive > 1.05 radiates warm halo into adjacent black pixels.
    engine.set_bloom_enabled(true);
    assert!(engine.bloom_enabled());
    assert!(engine.has_bloom_targets());

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&emissive_st, &quad, None).unwrap();
    engine.present().unwrap();
    let bloom_fb = read_rgba(&mut engine, ReadbackSource::Scene);
    let halo_px = px_rgba(&bloom_fb, 128, 76, 64);
    assert!(
        halo_px[0] > 18 && halo_px[0] > halo_px[1] && halo_px[1] > halo_px[2],
        "emissive HDR quad [6.0, 2.0, 0.4] must emit warm bloom halo outside quad (halo={halo_px:?})"
    );
    assert!(
        engine
            .last_pass_timings()
            .iter()
            .any(|p| p.label == "Bloom"),
        "PassProfiler must report aggregated Bloom row: {:?}",
        engine.last_pass_timings()
    );

    // 3. Mid-tone diffuse (0.6 < 1.05 soft-knee threshold) must produce ZERO bloom halo.
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&diffuse_st, &quad, None).unwrap();
    engine.present().unwrap();
    let diff_fb = read_rgba(&mut engine, ReadbackSource::Scene);
    let center_diff = px_rgba(&diff_fb, 128, 64, 64);
    let outside_diff = px_rgba(&diff_fb, 128, 76, 64);
    assert!(
        center_diff[0] > 150,
        "diffuse quad center must be lit: {center_diff:?}"
    );
    assert_eq!(
        outside_diff,
        [0, 0, 0, 255],
        "sub-threshold diffuse quad must produce zero bloom halo ({outside_diff:?})"
    );

    // 4. Debug views suppress Bloom cleanly even when bloom_enabled() == true.
    engine.set_render_debug_view(RenderDebugView::LinearDepth);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&emissive_st, &quad, None).unwrap();
    engine.present().unwrap();
    assert!(
        engine
            .last_pass_timings()
            .iter()
            .all(|p| p.label != "Bloom"),
        "Bloom must be suppressed while a RenderDebugView is active"
    );
    engine.set_render_debug_view(RenderDebugView::Off);

    // 4b. Suspend/resume recovery: `suspend_surface()` frees Bloom targets, and rendering after
    //     same-size `resize(128, 128)` must lazily recreate Bloom targets and emit the halo again.
    engine.suspend_surface();
    assert!(!engine.has_bloom_targets());
    engine.resize(128, 128);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&emissive_st, &quad, None).unwrap();
    engine.present().unwrap();
    assert!(
        engine.has_bloom_targets(),
        "Bloom targets must lazily recover after suspend_surface + same-size resize"
    );
    let recovered_fb = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        px_rgba(&recovered_fb, 128, 76, 64),
        halo_px,
        "recovered Bloom halo after suspend_surface must match pre-suspend halo"
    );

    // 5. Teardown frees Bloom pyramid and restores bit-identical baseline output.
    engine.set_bloom_enabled(false);
    assert!(!engine.bloom_enabled());
    assert!(!engine.has_bloom_targets());
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&emissive_st, &quad, None).unwrap();
    engine.present().unwrap();
    let restored = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        restored, baseline,
        "disabling Bloom must restore bit-identical output"
    );
}

#[test]
fn phase6_gtao_crevice_darkening_standalone_ssr_isolation_odd_size_and_debug_view() {
    if cfg!(target_os = "android") {
        return;
    }

    // Left-handed Z-up look-at matrix matching OpenKOR world space (camera looks +Y, +Z up).
    let look_at_lh = |eye: [f32; 3], target: [f32; 3], up: [f32; 3]| -> [f32; 16] {
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let norm = |v: [f32; 3]| {
            let l = dot(v, v).sqrt().max(1e-6);
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let zaxis = norm(sub(target, eye));
        let xaxis = norm(cross(up, zaxis));
        let yaxis = cross(zaxis, xaxis);
        [
            xaxis[0],
            yaxis[0],
            zaxis[0],
            0.0,
            xaxis[1],
            yaxis[1],
            zaxis[1],
            0.0,
            xaxis[2],
            yaxis[2],
            zaxis[2],
            0.0,
            -dot(xaxis, eye),
            -dot(yaxis, eye),
            -dot(zaxis, eye),
            1.0,
        ]
    };

    let view_4x4 = look_at_lh([0.0, -4.5, 2.8], [0.0, 0.5, 0.2], [0.0, 0.0, 1.0]);
    let near_z = 0.5_f32;
    let far_z = 120.0_f32;
    let q = far_z / (far_z - near_z);
    let proj_4x4 = [
        1.1,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.1,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0, //
    ];

    // Ground plane at Z = 0, plus a vertical wall / overhanging block right behind the crevice.
    let ground_verts = [
        Vertex3D::new(
            [-12.0, -4.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [12.0, -4.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-12.0, 16.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [12.0, 16.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    // Vertical wall rising out of the ground at y = 1.0 (x in [-1.8, 1.8], z in [0.0, 1.6])
    // creating a strong 90-degree ground-wall contact crevice right along y = 0.6..1.0.
    let wall_verts = [
        Vertex3D::new(
            [-1.8, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [1.8, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-1.8, 1.0, 1.6],
            [0.0, -1.0, 0.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [1.8, 1.0, 1.6],
            [0.0, -1.0, 0.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    // Sky dome patch at top of screen (IS_SKY must stay unaffected by AO).
    let sky_verts = [
        Vertex3D::new(
            [-30.0, 40.0, 15.0],
            [0.0, -1.0, 0.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [30.0, 40.0, 15.0],
            [0.0, -1.0, 0.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-30.0, 40.0, 60.0],
            [0.0, -1.0, 0.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [30.0, 40.0, 60.0],
            [0.0, -1.0, 0.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];

    let mk_3d_state = |w: u32, h: u32, is_sky: bool| {
        let mut st = Draw3DState {
            primitive: PrimitiveType::TriangleStrip,
            is_rhw: false,
            has_normal: true,
            pixel_viewport: PixelViewport::full(w, h),
            logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
            view_matrix: view_4x4,
            proj_matrix: proj_4x4,
            cull_mode: CullMode::None,
            z_enable: true,
            z_write_enable: true,
            lighting_enable: !is_sky,
            color_vertex: false,
            global_ambient: [0.0, 0.0, 0.0, 1.0],
            unlit_tint_rgba: if is_sky {
                [0.2, 0.5, 0.9, 1.0]
            } else {
                [1.0; 4]
            },
            material: MaterialDesc {
                diffuse: [0.8, 0.8, 0.8, 1.0],
                ambient: [0.8, 0.8, 0.8, 1.0],
                emissive: [0.0; 4],
            },
            ..Default::default()
        };
        if is_sky {
            st.semantic_material.flags |= SurfaceFlags::IS_SKY;
            st.stages[0].color_op = 2;
            st.stages[0].color_arg1 = 0;
        } else {
            st.stages[0].color_op = 2;
            st.stages[0].color_arg1 = 0;
        }
        st.stages[1].color_op = 1;
        st
    };

    for msaa in [1u32, 4u32] {
        let mut engine = new_test_engine(128, 128);
        let eff_msaa = engine.set_msaa_samples(msaa);
        // Standalone GTAO without SSR (`ReflectionQuality::Medium`).
        engine.set_reflection_quality(ReflectionQuality::Medium);

        let render_scene = |eng: &mut RenderEngine,
                            w: u32,
                            h: u32,
                            ao_on: bool,
                            debug_view: RenderDebugView,
                            draw_translucent_quad: bool|
         -> Vec<u8> {
            eng.set_ao_enabled(ao_on);
            eng.set_render_debug_view(debug_view);
            eng.set_primary_camera_matrices(&view_4x4, &proj_4x4);
            let ground_st = mk_3d_state(w, h, false);
            let sky_st = mk_3d_state(w, h, true);
            let prepass_on = eng.begin_prepass();
            if prepass_on {
                eng.draw_3d(&ground_st, &ground_verts, None).unwrap();
                eng.draw_3d(&ground_st, &wall_verts, None).unwrap();
                eng.end_prepass();
                eng.clear(ClearFlags::COLOR, [0.1, 0.2, 0.4, 1.0], 1.0, None);
            } else {
                eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.4, 1.0], 1.0, None);
            }
            eng.begin_clustered_view(&ClusteredViewDesc {
                view_matrix: view_4x4,
                proj_matrix: proj_4x4,
                pixel_viewport: PixelViewport::full(w, h),
                near_z,
                far_z,
                sky_ambient: [0.65, 0.65, 0.65, 1.0],
                ground_ambient: [0.65, 0.65, 0.65, 1.0],
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &[],
                local_lights: &[],
            });
            eng.draw_3d(&sky_st, &sky_verts, None).unwrap();
            eng.draw_3d(&ground_st, &ground_verts, None).unwrap();
            eng.draw_3d(&ground_st, &wall_verts, None).unwrap();
            if eng.desktop_ssr_active() {
                eng.execute_ssr_pass();
            }
            eng.end_clustered_view();

            if prepass_on {
                eng.begin_post_ssr_scene_pass();
            }
            if draw_translucent_quad {
                let mut trans_st = mk_3d_state(w, h, false);
                trans_st.alpha_blend_enable = true;
                trans_st.src_blend = BlendFactor::SrcAlpha;
                trans_st.dst_blend = BlendFactor::InvSrcAlpha;
                trans_st.z_write_enable = false;
                trans_st.lighting_enable = false;
                trans_st.unlit_tint_rgba = [0.1, 0.1, 0.1, 0.5];
                let t_verts = [
                    Vertex3D::new(
                        [-1.0, 0.0, 0.6],
                        [0.0, -1.0, 0.0],
                        [255, 255, 255, 128],
                        [0.0, 0.0],
                        [0.0, 0.0],
                    ),
                    Vertex3D::new(
                        [1.0, 0.0, 0.6],
                        [0.0, -1.0, 0.0],
                        [255, 255, 255, 128],
                        [1.0, 0.0],
                        [0.0, 0.0],
                    ),
                    Vertex3D::new(
                        [-1.0, 0.0, 1.4],
                        [0.0, -1.0, 0.0],
                        [255, 255, 255, 128],
                        [0.0, 1.0],
                        [0.0, 0.0],
                    ),
                    Vertex3D::new(
                        [1.0, 0.0, 1.4],
                        [0.0, -1.0, 0.0],
                        [255, 255, 255, 128],
                        [1.0, 1.0],
                        [0.0, 0.0],
                    ),
                ];
                eng.draw_3d(&trans_st, &t_verts, None).unwrap();
            }
            // Pass 8 3D cabin interior (ForwardHemi, depth-cleared as in retail): MUST stay unaffected by GTAO.
            let cab_msaa = if prepass_on {
                eng.begin_cab_msaa_pass()
            } else {
                false
            };
            if !cab_msaa {
                eng.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None);
            }
            eng.begin_forward_hemi_view(&ForwardHemiViewDesc {
                sky_ambient: [0.3, 0.7, 0.3, 1.0],
                ground_ambient: [0.3, 0.7, 0.3, 1.0],
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &[],
                local_lights: &[],
            });
            let mut cab_st = ground_st.clone();
            cab_st.view_matrix = [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
            ];
            let cab_corner = [
                Vertex3D::new(
                    [2.5, -5.0, 5.0],
                    [0.0, 0.0, -1.0],
                    [255; 4],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ),
                Vertex3D::new(
                    [5.0, -5.0, 5.0],
                    [0.0, 0.0, -1.0],
                    [255; 4],
                    [1.0, 0.0],
                    [0.0, 0.0],
                ),
                Vertex3D::new(
                    [2.5, -1.5, 5.0],
                    [0.0, 0.0, -1.0],
                    [255; 4],
                    [0.0, 1.0],
                    [0.0, 0.0],
                ),
                Vertex3D::new(
                    [5.0, -1.5, 5.0],
                    [0.0, 0.0, -1.0],
                    [255; 4],
                    [1.0, 1.0],
                    [0.0, 0.0],
                ),
            ];
            eng.draw_3d(&cab_st, &cab_corner, None).unwrap();
            eng.end_forward_hemi_view();
            if cab_msaa {
                eng.end_cab_msaa_pass();
            } else if prepass_on {
                eng.end_post_ssr_scene_pass();
            }

            eng.present().unwrap();
            read_rgba(eng, ReadbackSource::Scene)
        };

        let fb_no_ao = render_scene(&mut engine, 128, 128, false, RenderDebugView::Off, false);
        assert!(!engine.has_prepass_targets());
        assert!(!engine.has_ao_targets());
        assert!(!engine.has_ssr_targets());

        let fb_ao = render_scene(&mut engine, 128, 128, true, RenderDebugView::Off, false);
        assert!(engine.desktop_prepass_active());
        assert!(engine.desktop_ao_active());
        assert!(!engine.desktop_ssr_active());
        assert!(engine.has_prepass_targets());
        assert!(engine.has_ao_targets());
        assert!(
            !engine.has_ssr_targets(),
            "standalone GTAO at ReflectionQuality::Medium must NOT allocate SSR targets"
        );
        assert!(
            engine.last_pass_timings().iter().any(|p| p.label == "GTAO"),
            "PassProfiler must report aggregated GTAO row: {:?}",
            engine.last_pass_timings()
        );

        // Scan central vertical column x=64 across ground/wall contact region to find maximum darkening.
        let mut max_darkening = 0i32;
        let mut min_crevice_luma = 255u8;
        for y in 40..105u32 {
            let p0 = px_rgba(&fb_no_ao, 128, 64, y);
            let p1 = px_rgba(&fb_ao, 128, 64, y);
            let diff = (p0[0] as i32) - (p1[0] as i32);
            if diff > max_darkening {
                max_darkening = diff;
                min_crevice_luma = p1[0];
            }
        }
        assert!(
            max_darkening >= 12,
            "msaa={eff_msaa}: GTAO must measurably darken ground-wall crevice (max_darkening={max_darkening})"
        );
        assert!(
            min_crevice_luma >= 60,
            "msaa={eff_msaa}: GTAO 0.28 floor must prevent crushing crevice to black (min_crevice_luma={min_crevice_luma})"
        );

        // Open ground on far left (x=12, y=108), sky (x=64, y=8), and 3D cab (x=112, y=96) stay unaffected.
        let open_no_ao = px_rgba(&fb_no_ao, 128, 12, 108);
        let open_ao = px_rgba(&fb_ao, 128, 12, 108);
        assert!(
            (open_no_ao[0] as i32 - open_ao[0] as i32).abs() <= 6,
            "msaa={eff_msaa}: open ground far from occluder must stay near unoccluded ({open_no_ao:?} vs {open_ao:?})"
        );
        let sky_no_ao = px_rgba(&fb_no_ao, 128, 64, 8);
        let sky_ao = px_rgba(&fb_ao, 128, 64, 8);
        assert_eq!(
            sky_no_ao, sky_ao,
            "msaa={eff_msaa}: sky must be unaffected by GTAO"
        );
        let cab_no_ao = px_rgba(&fb_no_ao, 128, 112, 96);
        let cab_ao = px_rgba(&fb_ao, 128, 112, 96);
        assert_eq!(
            cab_no_ao, cab_ao,
            "msaa={eff_msaa}: Pass 8 ForwardHemi 3D cabin must be unaffected by GTAO"
        );

        // AmbientOcclusion debug view: grayscale crevice darker than open ground + translucent alpha intact.
        let fb_dbg = render_scene(
            &mut engine,
            128,
            128,
            true,
            RenderDebugView::AmbientOcclusion,
            true,
        );
        let dbg_open = px_rgba(&fb_dbg, 128, 12, 108);
        let mut dbg_min_crevice = 255u8;
        for y in 40..105u32 {
            let p = px_rgba(&fb_dbg, 128, 64, y);
            assert!(
                (p[0] as i32 - p[1] as i32).abs() <= 2 && (p[1] as i32 - p[2] as i32).abs() <= 2,
                "msaa={eff_msaa}: AmbientOcclusion debug view must be grayscale ({p:?})"
            );
            dbg_min_crevice = dbg_min_crevice.min(p[0]);
        }
        assert!(
            dbg_open[0] > dbg_min_crevice + 18,
            "msaa={eff_msaa}: AmbientOcclusion debug view must contrast open ({dbg_open:?}) vs crevice ({dbg_min_crevice})"
        );

        // Combined GTAO + SSR (`ReflectionQuality::High`).
        engine.set_reflection_quality(ReflectionQuality::High);
        let _ = render_scene(&mut engine, 128, 128, true, RenderDebugView::Off, false);
        assert!(
            engine.has_prepass_targets() && engine.has_ao_targets() && engine.has_ssr_targets()
        );
        assert!(engine.last_pass_timings().iter().any(|p| p.label == "GTAO"));
        assert!(engine.last_pass_timings().iter().any(|p| p.label == "SSR"));

        // Odd render-target dimensions (129x65).
        engine.set_reflection_quality(ReflectionQuality::Medium);
        engine.resize(129, 65);
        let fb_odd_no_ao = render_scene(&mut engine, 129, 65, false, RenderDebugView::Off, false);
        let fb_odd_ao = render_scene(&mut engine, 129, 65, true, RenderDebugView::Off, false);
        let mut odd_max_dark = 0i32;
        for y in 20..56u32 {
            let p0 = px_rgba(&fb_odd_no_ao, 129, 64, y);
            let p1 = px_rgba(&fb_odd_ao, 129, 64, y);
            odd_max_dark = odd_max_dark.max((p0[0] as i32) - (p1[0] as i32));
        }
        assert!(
            odd_max_dark >= 10,
            "msaa={eff_msaa}: odd-dimension 129x65 GTAO must darken crevice cleanly (odd_max_dark={odd_max_dark})"
        );

        // Grazing-angle (~80 deg incidence) flat road plane with NO occluder must NOT darken
        // (regression test against per-slice `clamp(..., 0.0, 1.0)` under-integrating tilted slices).
        engine.resize(128, 128);
        let grazing_view = look_at_lh([0.0, -6.0, 1.0], [0.0, 4.0, 0.6], [0.0, 0.0, 1.0]);
        let render_grazing_road = |eng: &mut RenderEngine, ao_on: bool| -> Vec<u8> {
            eng.set_ao_enabled(ao_on);
            eng.set_render_debug_view(RenderDebugView::Off);
            eng.set_primary_camera_matrices(&grazing_view, &proj_4x4);
            let mut road_st = mk_3d_state(128, 128, false);
            road_st.view_matrix = grazing_view;
            let flat_road = [
                Vertex3D::new(
                    [-30.0, -5.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [255; 4],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ),
                Vertex3D::new(
                    [30.0, -5.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [255; 4],
                    [1.0, 0.0],
                    [0.0, 0.0],
                ),
                Vertex3D::new(
                    [-30.0, 40.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [255; 4],
                    [0.0, 1.0],
                    [0.0, 0.0],
                ),
                Vertex3D::new(
                    [30.0, 40.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [255; 4],
                    [1.0, 1.0],
                    [0.0, 0.0],
                ),
            ];
            let prepass_on = eng.begin_prepass();
            if prepass_on {
                eng.draw_3d(&road_st, &flat_road, None).unwrap();
                eng.end_prepass();
                eng.clear(ClearFlags::COLOR, [0.1, 0.2, 0.4, 1.0], 1.0, None);
            } else {
                eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.4, 1.0], 1.0, None);
            }
            eng.begin_clustered_view(&ClusteredViewDesc {
                view_matrix: grazing_view,
                proj_matrix: proj_4x4,
                pixel_viewport: PixelViewport::full(128, 128),
                near_z,
                far_z,
                sky_ambient: [0.65, 0.65, 0.65, 1.0],
                ground_ambient: [0.65, 0.65, 0.65, 1.0],
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &[],
                local_lights: &[],
            });
            eng.draw_3d(&road_st, &flat_road, None).unwrap();
            eng.end_clustered_view();
            eng.present().unwrap();
            read_rgba(eng, ReadbackSource::Scene)
        };
        let graz_no_ao = render_grazing_road(&mut engine, false);
        let graz_ao = render_grazing_road(&mut engine, true);
        let g0 = px_rgba(&graz_no_ao, 128, 64, 88);
        let g1 = px_rgba(&graz_ao, 128, 64, 88);
        assert!(
            (g0[0] as i32 - g1[0] as i32).abs() <= 6,
            "msaa={eff_msaa}: grazing-angle unoccluded flat road must not falsely darken under GTAO ({g0:?} vs {g1:?})"
        );

        // Full teardown releases Prepass and AO VRAM cleanly.
        engine.set_ao_enabled(false);
        assert!(!engine.desktop_prepass_active());
        assert!(!engine.has_ao_targets());
        assert!(!engine.has_prepass_targets());
    }
}

#[test]
fn phase6_fxaa_1x_smoothing_ui_sharpness_and_msaa_bypass() {
    let mut engine = new_test_engine(128, 128);
    assert_eq!(engine.msaa_samples(), 1);
    assert!(!engine.fxaa_enabled());
    assert!(!engine.has_fxaa_target());

    // High-contrast diagonal 3D white triangle covering the lower-left half of the screen.
    let id = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    let near_z = 1.0_f32;
    let far_z = 100.0_f32;
    let q = far_z / (far_z - near_z);
    let proj = [
        1.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0, //
    ];
    let diag_tri = [
        Vertex3D::new(
            [-10.0, -10.0, 10.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [8.0, -10.0, 10.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-10.0, 6.0, 10.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleList,
        is_rhw: false,
        has_normal: false,
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        view_matrix: id,
        proj_matrix: proj,
        cull_mode: CullMode::None,
        z_enable: false,
        z_write_enable: false,
        lighting_enable: false,
        color_vertex: false,
        unlit_tint_rgba: [1.0, 1.0, 1.0, 1.0],
        ..Default::default()
    };
    st.stages[0].color_op = 2;
    st.stages[0].color_arg1 = 0;
    st.stages[1].color_op = 1;

    // 1x1 white texture for crisp 1px post-resolve 2D HUD bar at x = 110.
    let white_px = [255u8, 255, 255, 255];
    let white_tex = engine
        .upload_texture(
            TextureId::INVALID,
            &[TextureMipLevel {
                width: 1,
                height: 1,
                pitch: 4,
                data: &white_px,
            }],
            TextureUploadDesc {
                format: PixelFormat::Argb8888,
                color_key: None,
                palette: None,
                generate_mipmaps: false,
                color_space: TextureColorSpace::Srgb,
            },
        )
        .unwrap();
    let uv_clamp = [0.0, 0.0, 1.0, 1.0];
    let ui_bar = [
        Vertex2D::new([110.0, 16.0], [0.0, 0.0], [255; 4], uv_clamp),
        Vertex2D::new([111.0, 16.0], [1.0, 0.0], [255; 4], uv_clamp),
        Vertex2D::new([111.0, 112.0], [1.0, 1.0], [255; 4], uv_clamp),
        Vertex2D::new([110.0, 16.0], [0.0, 0.0], [255; 4], uv_clamp),
        Vertex2D::new([111.0, 112.0], [1.0, 1.0], [255; 4], uv_clamp),
        Vertex2D::new([110.0, 112.0], [0.0, 1.0], [255; 4], uv_clamp),
    ];
    let ui_desc = Draw2DBatchDesc {
        source: Quad2DSource::Texture(white_tex),
        filter: FilterMode::Nearest,
        color_key: false,
        sharp_2d: false,
        output_box: ScissorRect {
            x: 0,
            y: 0,
            width: 128,
            height: 128,
        },
        logical_width: 128,
        logical_height: 128,
    };

    let render_fxaa_frame = |eng: &mut RenderEngine| -> Vec<u8> {
        eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        eng.draw_3d(&st, &diag_tri, None).unwrap();
        eng.resolve_hdr_to_ldr();
        eng.draw_2d_quads(&ui_desc, &ui_bar);
        eng.present().unwrap();
        read_rgba(eng, ReadbackSource::Scene)
    };

    let count_intermediate_diag_pixels = |fb: &[u8]| -> usize {
        let mut count = 0usize;
        for y in 20..108u32 {
            for x in 10..95u32 {
                let r = px_rgba(fb, 128, x, y)[0];
                if r > 20 && r < 235 {
                    count += 1;
                }
            }
        }
        count
    };

    // 1. FXAA OFF at 1x MSAA: jagged aliased edge (0 intermediate pixels).
    let fb_off = render_fxaa_frame(&mut engine);
    assert_eq!(count_intermediate_diag_pixels(&fb_off), 0);
    assert!(!engine.has_fxaa_target());
    assert!(engine.last_pass_timings().iter().all(|p| p.label != "FXAA"));

    // 2. FXAA ON at 1x MSAA: diagonal 3D edge smoothed, post-resolve 1px UI bar stays sharp!
    engine.set_fxaa_enabled(true);
    assert!(engine.fxaa_active());
    let fb_on = render_fxaa_frame(&mut engine);
    let smoothed = count_intermediate_diag_pixels(&fb_on);
    assert!(
        smoothed >= 25,
        "1x MSAA FXAA must smooth diagonal 3D edge (intermediate pixels={smoothed})"
    );
    assert!(engine.has_fxaa_target());
    assert!(
        engine.last_pass_timings().iter().any(|p| p.label == "FXAA"),
        "PassProfiler must report FXAA row at 1x MSAA: {:?}",
        engine.last_pass_timings()
    );
    // 1px post-resolve 2D HUD bar at x=110 must remain untouched by FXAA.
    assert_eq!(px_rgba(&fb_on, 128, 109, 64), [0, 0, 0, 255]);
    assert_eq!(px_rgba(&fb_on, 128, 110, 64), [255, 255, 255, 255]);
    assert_eq!(px_rgba(&fb_on, 128, 111, 64), [0, 0, 0, 255]);

    // 3. Switching to 4x MSAA bypasses FXAA and frees fxaa_src_ldr cleanly.
    let eff_msaa = engine.set_msaa_samples(4);
    if eff_msaa > 1 {
        assert!(!engine.fxaa_active());
        assert!(!engine.has_fxaa_target());
        let _ = render_fxaa_frame(&mut engine);
        assert!(!engine.has_fxaa_target());
        assert!(
            engine.last_pass_timings().iter().all(|p| p.label != "FXAA"),
            "FXAA must not run when MSAA > 1"
        );
    }
}

#[test]
fn phase6_2_atmospheric_fog_altitude_horizon_sky_and_glass_droplet_modulation() {
    let mut engine = new_test_engine(128, 128);
    // Perspective camera at (0, 0, 0) looking along +Z (D3D7 view space = identity, so world == view).
    let near_z = 1.0_f32;
    let far_z = 500.0_f32;
    let q = far_z / (far_z - near_z);
    let proj_mat: [f32; 16] = [
        1.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        1.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0,
    ];
    // View matrix mapping world (X=right, Y=forward, Z=up) -> view (X=right, Y=up, Z=forward).
    let view_mat: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, // col 0: world X -> view X
        0.0, 0.0, 1.0, 0.0, // col 1: world Y -> view Z (forward)
        0.0, 1.0, 0.0, 0.0, // col 2: world Z -> view Y (up)
        0.0, 0.0, 0.0, 1.0,
    ];

    // Helper: dark unlit quad centered at NDC-projected world box.
    let mk_quad = |x0: f32, x1: f32, y: f32, z0: f32, z1: f32, col: [u8; 4]| -> [Vertex3D; 6] {
        let v = |x: f32, z: f32, u: f32, vv: f32| Vertex3D {
            pos: [x, y, z],
            normal: [0.0, -1.0, 0.0],
            color: col,
            uv0: [u, vv],
            uv1: [u, vv],
        };
        [
            v(x0, z0, 0.0, 0.0),
            v(x1, z0, 1.0, 0.0),
            v(x1, z1, 1.0, 1.0),
            v(x0, z0, 0.0, 0.0),
            v(x1, z1, 1.0, 1.0),
            v(x0, z1, 0.0, 1.0),
        ]
    };

    // Mid-range valley (z ≈ 0, y = 100 m) in left half, mid-range mountain (z ≈ 320 m, y = 100 m —
    // wait: place camera at z = 0 looking forward along +Y; to put both at equal 3D distance 120 m,
    // use two separate renders with camera moved to z=0 vs z=320 so both fill the viewport center!).
    let base_fog_state = |cam_z: f32, fog_color: [f32; 4]| -> Draw3DState {
        let mut st = Draw3DState {
            logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
            view_matrix: [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, -cam_z, 0.0, 1.0,
            ],
            proj_matrix: proj_mat,
            z_enable: true,
            z_write_enable: true,
            cull_mode: CullMode::None,
            lighting_enable: false,
            color_vertex: true,
            fog_enable: true,
            fog_mode: 3, // linear
            fog_start: 40.0,
            fog_end: 200.0,
            fog_color,
            global_ambient: [0.2, 0.4, 0.9, 1.0],
            ..Draw3DState::default()
        };
        st.stages[0].color_op = 2;
        st.stages[0].color_arg1 = 0;
        st.stages[1].color_op = 1;
        st
    };

    let render_single = |eng: &mut RenderEngine, st: &Draw3DState, verts: &[Vertex3D]| -> [u8; 4] {
        eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        eng.draw_3d(st, verts, None).unwrap();
        eng.resolve_hdr_to_ldr();
        eng.present().unwrap();
        let fb = read_rgba(eng, ReadbackSource::Scene);
        px_rgba(&fb, 128, 64, 64)
    };

    let fog_col = [0.8, 0.8, 0.8, 1.0];
    let dark_quad_valley = mk_quad(-150.0, 150.0, 110.0, -150.0, 150.0, [20, 20, 20, 255]);
    let dark_quad_mtn = mk_quad(-150.0, 150.0, 110.0, 170.0, 470.0, [20, 20, 20, 255]);
    let dark_quad_far_mtn = mk_quad(-300.0, 300.0, 230.0, 20.0, 620.0, [20, 20, 20, 255]);

    // 1. Classic baseline (`atmospheric_fog_enabled == false`): valley and mountain at equal distance
    //    have identical vertex-fog brightness.
    assert!(!engine.atmospheric_fog_enabled());
    let valley_classic = render_single(
        &mut engine,
        &base_fog_state(0.0, fog_col),
        &dark_quad_valley,
    );
    let mtn_classic = render_single(&mut engine, &base_fog_state(320.0, fog_col), &dark_quad_mtn);
    assert_eq!(valley_classic, mtn_classic);

    // 2. Atmospheric fog ON: mountain at z=320 m shows noticeably less fog than valley at z=0 m
    //    (darker green/red channels because less bright fog mixes onto dark quad), yet far-horizon
    //    mountain beyond `fog_end` converges cleanly to exact `fog_color` with zero pop-in or tint seam.
    engine.set_atmospheric_fog_enabled(true);
    let valley_atmos = render_single(
        &mut engine,
        &base_fog_state(0.0, fog_col),
        &dark_quad_valley,
    );
    let mtn_atmos = render_single(&mut engine, &base_fog_state(320.0, fog_col), &dark_quad_mtn);
    assert!(
        mtn_atmos[0] + 10 < valley_atmos[0],
        "high-elevation mountain must have less mid-range fog than valley: mtn={mtn_atmos:?} valley={valley_atmos:?}"
    );
    let far_mtn_atmos = render_single(
        &mut engine,
        &base_fog_state(320.0, fog_col),
        &dark_quad_far_mtn,
    );
    let far_mtn_classic = {
        engine.set_atmospheric_fog_enabled(false);
        let px = render_single(
            &mut engine,
            &base_fog_state(320.0, fog_col),
            &dark_quad_far_mtn,
        );
        engine.set_atmospheric_fog_enabled(true);
        px
    };
    assert!(
        (i32::from(far_mtn_atmos[0]) - i32::from(far_mtn_classic[0])).abs() <= 2
            && (i32::from(far_mtn_atmos[2]) - i32::from(far_mtn_classic[2])).abs() <= 2,
        "far-horizon mountain must converge to exact fog_color without sky seam: atmos={far_mtn_atmos:?} classic={far_mtn_classic:?}"
    );

    // 3. `IS_SKY` quad stays completely unaffected by atmospheric fog even with `fog_enable = true`.
    let mut sky_st = base_fog_state(0.0, fog_col);
    sky_st.semantic_material.flags |= openkor_render::SurfaceFlags::IS_SKY;
    let sky_quad = mk_quad(-300.0, 300.0, 230.0, -300.0, 300.0, [20, 40, 200, 255]);
    let sky_px = render_single(&mut engine, &sky_st, &sky_quad);
    assert!(
        sky_px[0] < 35 && sky_px[2] > 180,
        "IS_SKY must stay unaffected by atmospheric fog: {sky_px:?}"
    );

    // 4. `SURFACE_REFRACTIVE_GLASS` Stage 1 `SelectArg1` (2) modulates `t1.rgb` by `t0.rgb * 2.0`,
    //    while Stage 1 `Modulate` (4) room-lightmap glass remains unmodified.
    let bright_t0 = engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[openkor_render::Rgba8MipLevel {
                width: 2,
                height: 2,
                data: &[240, 240, 240, 255].repeat(4),
            }],
            false,
            false,
            openkor_render::TextureColorSpace::Srgb,
        )
        .unwrap();
    let mid_t1 = engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[openkor_render::Rgba8MipLevel {
                width: 2,
                height: 2,
                data: &[128, 128, 128, 255].repeat(4),
            }],
            false,
            false,
            openkor_render::TextureColorSpace::Srgb,
        )
        .unwrap();
    let mut glass_st = Draw3DState {
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        lighting_enable: false,
        fog_enable: false,
        ..Draw3DState::default()
    };
    glass_st.semantic_material.flags |= openkor_render::SurfaceFlags::REFRACTIVE_GLASS;
    glass_st.stages[0].texture = bright_t0;
    glass_st.stages[0].color_op = 4; // Modulate
    glass_st.stages[0].color_arg1 = 2; // Texture
    glass_st.stages[0].color_arg2 = 0; // Diffuse
    glass_st.stages[1].texture = mid_t1;
    glass_st.stages[1].color_op = 2; // SelectArg1 (cabin windshield glass_env)
    glass_st.stages[1].color_arg1 = 2; // Texture
    glass_st.stages[1].color_arg2 = 1; // Current
    let near_quad = mk_quad(-50.0, 50.0, 10.0, -50.0, 50.0, [255, 255, 255, 255]);

    let px_select_atmos = render_single(&mut engine, &glass_st, &near_quad);
    engine.set_atmospheric_fog_enabled(false);
    let px_select_classic = render_single(&mut engine, &glass_st, &near_quad);
    assert!(
        px_select_atmos[0] > px_select_classic[0] + 25,
        "SelectArg1 cabin refractive glass must brighten under bright specular t0 bead: atmos={px_select_atmos:?} classic={px_select_classic:?}"
    );

    // Stage 1 Modulate (world room-lightmap window) must stay identical with atmospheric fog ON vs OFF.
    glass_st.stages[1].color_op = 4; // Modulate
    let px_mod_classic = render_single(&mut engine, &glass_st, &near_quad);
    engine.set_atmospheric_fog_enabled(true);
    let px_mod_atmos = render_single(&mut engine, &glass_st, &near_quad);
    assert_eq!(
        px_mod_atmos, px_mod_classic,
        "Stage 1 Modulate world windows must never be double-modulated by droplet shader"
    );

    // 5. Turning atmospheric fog back OFF restores bit-identical Classic valley fog.
    engine.set_atmospheric_fog_enabled(false);
    let valley_restored = render_single(
        &mut engine,
        &base_fog_state(0.0, fog_col),
        &dark_quad_valley,
    );
    assert_eq!(valley_restored, valley_classic);
}

#[test]
fn phase7_1_compact_prepass_ssr_only_cab_and_split_hiz() {
    let w = 256u32;
    let h = 128u32;
    let mut engine = new_test_engine_msaa(w, h, 4);
    let msaa = engine.msaa_samples() as u64;
    let hdr_px = (w as u64) * (h as u64);

    // Baseline Off: only scene_hdr (8), scene_hdr_msaa (8*msaa if >1), scene_depth (4*msaa), scene_ldr (4).
    let expected_base =
        hdr_px * 8 + hdr_px * 4 * msaa + hdr_px * 4 + if msaa > 1 { hdr_px * 8 * msaa } else { 0 };
    assert_eq!(engine.estimated_target_vram_bytes(), expected_base);

    // 1. Standalone Desktop GTAO (`reflections = Medium`, `ao = true`):
    //    - Allocates `PrepassTargets` with 32-bit `Rgba8Unorm` `normal_rough` (4 B/px, 50% smaller
    //      than `Rgba16Float`) + `scene_depth_1x` (4 B/px if MSAA) + `AoTargets` (3 * half-res R8)
    //      + EnvProbe cubemap (`Medium` = 64).
    //    - Allocates ZERO `SsrTargets` and ZERO `cab_1x`.
    engine.set_reflection_quality(ReflectionQuality::Medium);
    engine.set_ao_enabled(true);
    assert!(engine.has_prepass_targets());
    assert!(engine.has_ao_targets());
    assert!(!engine.has_ssr_targets());

    let probe_bytes = |res: u32, mips: u32| -> u64 {
        let mut mip_bytes = 0u64;
        for level in 0..mips {
            let m = (res >> level).max(1) as u64;
            mip_bytes += m * m * 8;
        }
        6 * mip_bytes + (res as u64) * (res as u64) * 4
    };
    let prepass_bytes = hdr_px * 4
        + if msaa > 1 {
            hdr_px * 4 * msaa + hdr_px * 4
        } else {
            0
        };
    let ao_bytes = 3 * ((w / 2) as u64) * ((h / 2) as u64);
    let probe_64_bytes = probe_bytes(64, 7);
    let vram_gtao = engine.estimated_target_vram_bytes();
    assert_eq!(
        vram_gtao,
        expected_base + prepass_bytes + ao_bytes + probe_64_bytes,
        "standalone GTAO must use 32-bit Rgba8Unorm prepass and allocate zero cab_1x/SSR targets"
    );

    // Calling `begin_cab_msaa_pass()` inside `PostSsr1x` during standalone GTAO must return `false`
    // while keeping `PostSsr1x` active (zero unwanted MSAA re-seed).
    engine.begin_prepass();
    engine.end_prepass();
    engine.clear(ClearFlags::COLOR, [0.1, 0.2, 0.3, 1.0], 1.0, None);
    engine.begin_post_ssr_scene_pass();
    assert!(
        !engine.begin_cab_msaa_pass(),
        "standalone GTAO has no cab_1x so begin_cab_msaa_pass must return false"
    );
    engine.end_post_ssr_scene_pass();
    engine.present().unwrap();
    assert_eq!(engine.last_flush_stats().msaa_seed_blits, 0);

    // 2. Full Desktop SSR (`ReflectionQuality::High`, `ao = true`): upgrades cubemap 64 -> 128 and
    //    allocates split single-mip `depth_hiz_0` (1/2) + `depth_hiz_1` (1/4) + half-res
    //    `ssr_ping/pong` + `cab_1x` (if MSAA).
    engine.set_reflection_quality(ReflectionQuality::High);
    assert!(engine.has_ssr_targets());
    let ssr_w = (w / 2) as u64;
    let ssr_h = (h / 2) as u64;
    let hiz0 = ((w / 2) as u64) * ((h / 2) as u64) * 4;
    let hiz1 = ((w / 4) as u64) * ((h / 4) as u64) * 4;
    let cab_bytes = if msaa > 1 { hdr_px * 8 } else { 0 };
    let probe_delta = probe_bytes(128, 8) - probe_64_bytes;
    let expected_ssr_delta = 2 * ssr_w * ssr_h * 8 + hiz0 + hiz1 + cab_bytes + probe_delta;
    assert_eq!(
        engine.estimated_target_vram_bytes() - vram_gtao,
        expected_ssr_delta,
        "High SSR delta must match exact split Hi-Z + ping/pong + cab_1x + cubemap byte footprint"
    );

    // 3. Odd / tiny dimensions (`129×65` and `3×3`) execute split Hi-Z + SSR + Normals cleanly.
    for (ow, oh) in [(129u32, 65u32), (3u32, 3u32)] {
        engine.resize(ow, oh);
        engine.set_surface_wetness(1.0, 1.0, 1.0);
        engine.set_render_debug_view(RenderDebugView::Normals);
        engine.begin_prepass();
        engine.end_prepass();
        engine.clear(ClearFlags::COLOR, [0.1, 0.2, 0.4, 1.0], 1.0, None);
        engine.execute_ssr_pass();
        engine.present().unwrap();
    }
    engine.set_render_debug_view(RenderDebugView::Off);
}

#[test]
fn phase7_1_pass_fusion_ssr_cab_and_post_ssr_coalescing() {
    let w = 128u32;
    let h = 128u32;
    let mut engine = new_test_engine_msaa(w, h, 4);
    engine.set_reflection_quality(ReflectionQuality::High);
    engine.set_surface_wetness(1.0, 0.5, 1.0);
    let msaa = engine.msaa_samples();

    // Camera looking slightly downward over a horizontal wet road at Z=0, with cab + mirror quads.
    let view = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, -2.0, 0.0, 1.0, //
    ];
    let proj = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.001, 1.0, //
        0.0, 0.0, -0.2, 0.0, //
    ];
    let mut road_st = Draw3DState {
        pixel_viewport: PixelViewport::full(w, h),
        logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
        view_matrix: view,
        proj_matrix: proj,
        cull_mode: CullMode::None,
        lighting_enable: true,
        fog_enable: false,
        ..Draw3DState::default()
    };
    road_st.semantic_material.flags |= openkor_render::SurfaceFlags::WET_SURFACE;
    road_st.semantic_material.roughness = 0.25;
    let road_verts = [
        Vertex3D::new(
            [-20.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [60, 60, 65, 255],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [20.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [60, 60, 65, 255],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-20.0, 40.0, 0.0],
            [0.0, 0.0, 1.0],
            [60, 60, 65, 255],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [20.0, 40.0, 0.0],
            [0.0, 0.0, 1.0],
            [60, 60, 65, 255],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];

    let mut cab_st = Draw3DState {
        pixel_viewport: PixelViewport::full(w, h),
        logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
        view_matrix: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ],
        proj_matrix: proj,
        cull_mode: CullMode::None,
        lighting_enable: false,
        fog_enable: false,
        unlit_tint_rgba: [0.2, 0.85, 0.2, 1.0],
        ..Draw3DState::default()
    };
    let cab_verts = [
        Vertex3D::new(
            [-4.0, -4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-1.0, -4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-4.0, -1.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-1.0, -1.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];

    let quad_idx: [u32; 6] = [0, 1, 2, 2, 1, 3];

    // 1. Live-shaped frame: Prepass -> Pass 5 -> Pass 6 SSR -> Pass 7 PostSsr1x -> Pass 8 CabMsaa
    //    -> trailing PostSsr1x top mirror. Both composites must fuse cleanly.
    engine.begin_prepass();
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.end_prepass();

    engine.clear(ClearFlags::COLOR, [0.15, 0.25, 0.55, 1.0], 1.0, None);
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.execute_ssr_pass();

    engine.begin_post_ssr_scene_pass();
    let mut trans_st = cab_st.clone();
    trans_st.alpha_blend_enable = true;
    trans_st.src_blend = BlendFactor::SrcAlpha;
    trans_st.dst_blend = BlendFactor::InvSrcAlpha;
    trans_st.z_write_enable = false;
    trans_st.unlit_tint_rgba = [0.9, 0.1, 0.1, 0.4];
    engine
        .draw_3d(&trans_st, &cab_verts, Some(&quad_idx))
        .unwrap();
    engine.end_post_ssr_scene_pass();

    let in_cab = engine.begin_cab_msaa_pass();
    assert_eq!(in_cab, msaa > 1);
    if !in_cab {
        engine.begin_post_ssr_scene_pass();
    }
    cab_st.unlit_tint_rgba = [0.1, 0.9, 0.2, 1.0];
    engine
        .draw_3d(&cab_st, &cab_verts, Some(&quad_idx))
        .unwrap();
    if in_cab {
        engine.end_cab_msaa_pass();
    } else {
        engine.end_post_ssr_scene_pass();
    }

    // Trailing PostSsr1x top mirror sub-rect.
    engine.begin_post_ssr_scene_pass();
    engine.clear(
        ClearFlags::COLOR_AND_DEPTH,
        [0.95, 0.85, 0.1, 1.0],
        1.0,
        Some(ScissorRect {
            x: 32,
            y: 4,
            width: 64,
            height: 20,
        }),
    );
    engine.end_post_ssr_scene_pass();
    engine.resolve_hdr_to_ldr();
    engine.present().unwrap();

    let stats_fused = engine.last_flush_stats();
    assert_eq!(stats_fused.msaa_seed_blits, 0);
    let expected_fused = if msaa > 1 { 2 } else { 1 };
    assert_eq!(
        stats_fused.fused_composite_passes, expected_fused,
        "SSR composite and Cab composite must both fuse into their following PostSsr1x passes"
    );
    let fb_fused = read_rgba(&mut engine, ReadbackSource::Scene);
    // Top mirror sub-rect pixel (64, 12) must show yellow clear on top of the frame.
    let top_px = &fb_fused[((12 * w + 64) * 4) as usize..((12 * w + 64) * 4 + 4) as usize];
    assert!(
        top_px[0] > 180 && top_px[1] > 160 && top_px[2] < 80,
        "trailing fused PostSsr1x top mirror must remain yellow: {top_px:?}"
    );
    // Cab quad pixel in lower-left must show bright green cab composited onto scene_hdr.
    let cab_px = &fb_fused[((96 * w + 24) * 4) as usize..((96 * w + 24) * 4 + 4) as usize];
    assert!(
        cab_px[1] > cab_px[0] + 50 && cab_px[1] > 120,
        "fused CabComposite must composite green cab onto scene_hdr: {cab_px:?}"
    );

    // 2. Standalone fallback: `execute_ssr_pass()` with NO following `PostSsr1x` must execute
    //    standalone Pass 6b cleanly with `fused_composite_passes == 0`.
    engine.begin_prepass();
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.end_prepass();
    engine.clear(ClearFlags::COLOR, [0.15, 0.25, 0.55, 1.0], 1.0, None);
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.execute_ssr_pass();
    engine.resolve_hdr_to_ldr();
    engine.present().unwrap();
    let stats_standalone = engine.last_flush_stats();
    assert_eq!(stats_standalone.fused_composite_passes, 0);
    assert_eq!(stats_standalone.msaa_seed_blits, 0);

    // 3. Consecutive 1x `PostSsr1x` coalescing at 1x MSAA renders both distinct quads cleanly,
    //    and an intervening `capture_glass_refraction` barrier splits them so capture sees only the first.
    engine.set_msaa_samples(1);
    let right_verts = [
        Vertex3D::new(
            [1.0, -4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [4.0, -4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [1.0, -1.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [4.0, -1.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    let mut red_opaque_st = cab_st.clone();
    red_opaque_st.unlit_tint_rgba = [0.95, 0.1, 0.1, 1.0];
    engine.begin_prepass();
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.end_prepass();
    engine.clear(ClearFlags::COLOR, [0.15, 0.25, 0.55, 1.0], 1.0, None);
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.execute_ssr_pass();
    engine.begin_post_ssr_scene_pass();
    engine
        .draw_3d(&cab_st, &cab_verts, Some(&quad_idx))
        .unwrap();
    engine.end_post_ssr_scene_pass();
    engine.begin_post_ssr_scene_pass();
    engine
        .draw_3d(&red_opaque_st, &right_verts, Some(&quad_idx))
        .unwrap();
    engine.end_post_ssr_scene_pass();
    engine.resolve_hdr_to_ldr();
    engine.present().unwrap();
    let stats_coalesced = engine.last_flush_stats();
    assert_eq!(stats_coalesced.fused_composite_passes, 1);
    assert_eq!(stats_coalesced.msaa_seed_blits, 0);
    let fb_coalesced = read_rgba(&mut engine, ReadbackSource::Scene);
    let left_px = &fb_coalesced[((96 * w + 24) * 4) as usize..((96 * w + 24) * 4 + 4) as usize];
    let right_px = &fb_coalesced[((96 * w + 104) * 4) as usize..((96 * w + 104) * 4 + 4) as usize];
    assert!(
        left_px[1] > left_px[0] + 50 && left_px[1] > 120,
        "first coalesced PostSsr1x green quad must render: {left_px:?}"
    );
    assert!(
        right_px[0] > right_px[1] + 50 && right_px[0] > 120,
        "second coalesced PostSsr1x red quad must render: {right_px:?}"
    );

    // 3b. Intervening `capture_glass_refraction` barrier between two `PostSsr1x` passes must NOT
    //     coalesce across the capture: capture sees the first quad (green) and not the second (red).
    let glass_tex = engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[openkor_render::Rgba8MipLevel {
                width: 64,
                height: 64,
                data: &[0u8; 64 * 64 * 4],
            }],
            false,
            false,
            openkor_render::TextureColorSpace::Srgb,
        )
        .unwrap();
    let full_screen_verts = [
        Vertex3D::new(
            [-4.0, -4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [4.0, -4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-4.0, 4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [4.0, 4.0, 4.0],
            [0.0, 0.0, -1.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    engine.begin_prepass();
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.end_prepass();
    engine.clear(ClearFlags::COLOR, [0.15, 0.25, 0.55, 1.0], 1.0, None);
    engine
        .draw_3d(&road_st, &road_verts, Some(&quad_idx))
        .unwrap();
    engine.execute_ssr_pass();
    engine.begin_post_ssr_scene_pass();
    engine
        .draw_3d(&cab_st, &full_screen_verts, Some(&quad_idx))
        .unwrap();
    engine.end_post_ssr_scene_pass();
    assert!(engine.capture_glass_refraction(glass_tex));
    engine.begin_post_ssr_scene_pass();
    engine
        .draw_3d(&red_opaque_st, &full_screen_verts, Some(&quad_idx))
        .unwrap();
    engine.end_post_ssr_scene_pass();
    engine.resolve_hdr_to_ldr();
    engine.present().unwrap();
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let mut glass_vis = cab_st.clone();
    glass_vis.unlit_tint_rgba = [1.0, 1.0, 1.0, 1.0];
    glass_vis.stages[0].texture = glass_tex;
    glass_vis.stages[0].color_op = 2; // SelectArg1
    glass_vis.stages[0].color_arg1 = 2; // Texture
    engine
        .draw_3d(&glass_vis, &full_screen_verts, Some(&quad_idx))
        .unwrap();
    engine.resolve_hdr_to_ldr();
    engine.present().unwrap();
    let fb_glass = read_rgba(&mut engine, ReadbackSource::Scene);
    let g_px = &fb_glass[((64 * w + 64) * 4) as usize..((64 * w + 64) * 4 + 4) as usize];
    assert!(
        g_px[1] > g_px[0] + 50 && g_px[1] > 120,
        "capture_glass_refraction barrier between PostSsr1x passes must capture green (first pass), not red (second pass): {g_px:?}"
    );
}

#[test]
fn phase7_1_auto_render_scale_adapts_across_resizes() {
    let mut engine = new_test_engine(1920, 1080);
    assert!(!engine.auto_render_scale());
    assert_eq!(engine.hdr_size(), (1920, 1080));

    let s1 = engine.set_auto_render_scale(true);
    assert!(engine.auto_render_scale());
    assert!((s1 - 1.00).abs() < 1e-5);
    assert_eq!(engine.scene_size(), (1920, 1080));
    assert_eq!(engine.hdr_size(), (1920, 1080));

    engine.resize(2560, 1440);
    assert!(engine.auto_render_scale());
    assert!((engine.render_scale() - 0.85).abs() < 1e-5);
    assert_eq!(engine.scene_size(), (2560, 1440));
    assert_eq!(engine.hdr_size(), (2176, 1224));

    engine.resize(3024, 1964);
    assert!(engine.auto_render_scale());
    assert!((engine.render_scale() - 0.67).abs() < 1e-5);
    assert_eq!(engine.scene_size(), (3024, 1964));
    assert_eq!(engine.hdr_size(), (2026, 1316));

    // Explicit `set_render_scale` disables Auto and locks to 75% across resizes.
    let explicit = engine.set_render_scale(0.75);
    assert!(!engine.auto_render_scale());
    assert!((explicit - 0.75).abs() < 1e-5);
    engine.resize(1920, 1080);
    assert!(!engine.auto_render_scale());
    assert_eq!(engine.scene_size(), (1920, 1080));
    assert_eq!(engine.hdr_size(), (1440, 810));
}

#[test]
fn phase7_2_gpu_instancing() {
    use openkor_render::{
        CsmCameraBasis, CsmCascadeCache, CsmPlanInput, InstanceTransform, ReflectionQuality,
        ShadowDrawDesc, ShadowQuality,
    };

    let mut engine = new_test_engine(128, 128);
    let view_mat: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, -1.0, 0.0, //
        0.0, 0.0, 20.0, 1.0,
    ];
    let near_z = 1.0_f32;
    let far_z = 100.0_f32;
    let q = far_z / (far_z - near_z);
    let proj_mat: [f32; 16] = [
        2.0,
        0.0,
        0.0,
        0.0, //
        0.0,
        2.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        q,
        1.0, //
        0.0,
        0.0,
        -q * near_z,
        0.0,
    ];

    let unit_quad_verts = [
        Vertex3D::new(
            [-0.8, -0.8, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [0.8, -0.8, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [0.8, 0.8, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-0.8, 0.8, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    let unit_quad_idx = [0u32, 1, 2, 0, 2, 3];
    let static_buf = engine
        .upload_static_buffer(&unit_quad_verts, &unit_quad_idx)
        .unwrap();

    let translate = |x: f32, y: f32, z: f32| -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            x, y, z, 1.0,
        ]
    };

    let mut instances = Vec::with_capacity(16);
    for gy in 0..4 {
        for gx in 0..4 {
            let x = -6.0 + gx as f32 * 4.0;
            let y = -6.0 + gy as f32 * 4.0;
            let r = 0.25 + 0.22 * gx as f32;
            let g = 0.25 + 0.22 * gy as f32;
            let b = 0.9 - 0.15 * ((gx + gy) as f32 / 2.0);
            instances.push(InstanceTransform {
                world_matrix: translate(x, y, 0.0),
                tint_rgba: [r, g, b, 1.0],
            });
        }
    }

    let mut base_state = Draw3DState {
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        cull_mode: CullMode::None,
        has_normal: true,
        lighting_enable: false,
        ..Draw3DState::default()
    };
    base_state.stages[0].color_op = 2; // SelectArg1
    base_state.stages[0].color_arg1 = 0; // Diffuse

    // 1. Reference: 16 single-instance static draws vs 1 hardware-instanced static draw
    //    vs 1 hardware-instanced dynamic draw (including TriangleFan).
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    for inst in &instances {
        let mut st = base_state.clone();
        st.world_matrix = inst.world_matrix;
        st.unlit_tint_rgba = inst.tint_rgba;
        engine.draw_3d_static(&st, static_buf, 0, 6).unwrap();
    }
    engine.present().unwrap();
    let stats_ref = engine.last_flush_stats();
    assert_eq!(stats_ref.draw_calls_3d, 16);
    assert_eq!(stats_ref.instanced_draw_calls_3d, 0);
    assert_eq!(stats_ref.instances_drawn_3d, 16);
    let fb_ref = read_rgba(&mut engine, ReadbackSource::Scene);

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    // Empty instance slice is a clean Ok(()) no-op.
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &[])
        .unwrap();
    engine
        .draw_3d_instanced(&base_state, &unit_quad_verts, Some(&unit_quad_idx), &[])
        .unwrap();
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances)
        .unwrap();
    engine.present().unwrap();
    let stats_static_inst = engine.last_flush_stats();
    assert_eq!(stats_static_inst.draw_calls_3d, 1);
    assert_eq!(stats_static_inst.instanced_draw_calls_3d, 1);
    assert_eq!(stats_static_inst.instances_drawn_3d, 16);
    let fb_static_inst = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        fb_static_inst, fb_ref,
        "draw_3d_static_instanced must match 16 single-instance draws byte-for-byte"
    );

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d_instanced(
            &base_state,
            &unit_quad_verts,
            Some(&unit_quad_idx),
            &instances,
        )
        .unwrap();
    engine.present().unwrap();
    let stats_dyn_inst = engine.last_flush_stats();
    assert_eq!(stats_dyn_inst.draw_calls_3d, 1);
    assert_eq!(stats_dyn_inst.instanced_draw_calls_3d, 1);
    assert_eq!(stats_dyn_inst.instances_drawn_3d, 16);
    let fb_dyn_inst = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        fb_dyn_inst, fb_ref,
        "draw_3d_instanced must match 16 single-instance draws byte-for-byte"
    );

    let mut fan_state = base_state.clone();
    fan_state.primitive = PrimitiveType::TriangleFan;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d_instanced(&fan_state, &unit_quad_verts, None, &instances)
        .unwrap();
    engine.present().unwrap();
    let fb_fan_inst = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        fb_fan_inst, fb_ref,
        "TriangleFan draw_3d_instanced must match reference byte-for-byte"
    );

    // 2. MaterialUniforms deduplication & ClearSubRect reset: two identical-material draws
    //    separated by a scissored ClearSubRect must re-bind @group(2) cleanly on the second draw.
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances[..8])
        .unwrap();
    engine.clear(
        ClearFlags::DEPTH,
        [0.0, 0.0, 0.0, 1.0],
        1.0,
        Some(ScissorRect {
            x: 0,
            y: 0,
            width: 128,
            height: 64,
        }),
    );
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances[8..])
        .unwrap();
    engine.present().unwrap();
    let fb_split = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        fb_split, fb_ref,
        "ClearSubRect between identical-material draws must reset last_mat_off and keep parity"
    );

    // 2b. Interleaved `DrawHdr2D` between identical-material 3D draws must also reset `last_mat_off`.
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances[..8])
        .unwrap();
    let tiny_2d_quad = [
        Vertex2D::new([0.0, 0.0], [0.0, 0.0], [0, 0, 0, 255], [0.0, 0.0, 1.0, 1.0]),
        Vertex2D::new([1.0, 0.0], [1.0, 0.0], [0, 0, 0, 255], [0.0, 0.0, 1.0, 1.0]),
        Vertex2D::new([1.0, 1.0], [1.0, 1.0], [0, 0, 0, 255], [0.0, 0.0, 1.0, 1.0]),
    ];
    engine.draw_2d_quads(
        &Draw2DBatchDesc {
            source: Quad2DSource::Solid,
            filter: FilterMode::Nearest,
            color_key: false,
            sharp_2d: false,
            output_box: ScissorRect {
                x: 0,
                y: 0,
                width: 128,
                height: 128,
            },
            logical_width: 128,
            logical_height: 128,
        },
        &tiny_2d_quad,
    );
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances[8..])
        .unwrap();
    engine.present().unwrap();
    let fb_split_2d = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        fb_split_2d, fb_ref,
        "DrawHdr2D between identical-material draws must reset last_mat_off and keep parity"
    );

    // 3. uses_per_draw_lights contract + Prepass + PostSsr1x + EnvProbe instancing.
    engine.set_reflection_quality(ReflectionQuality::High);
    assert!(engine.uses_per_draw_lights(false));
    assert!(engine.uses_per_draw_lights(true));
    engine.begin_prepass();
    assert!(
        !engine.uses_per_draw_lights(false),
        "Prepass must report uses_per_draw_lights(false) == false even before begin_clustered_view"
    );
    assert!(
        !engine.uses_per_draw_lights(true),
        "Prepass must report uses_per_draw_lights(true) == false"
    );
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances)
        .unwrap();
    engine.end_prepass();

    engine.begin_clustered_view(&ClusteredViewDesc {
        view_matrix: view_mat,
        proj_matrix: proj_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        near_z,
        far_z,
        sky_ambient: [0.3, 0.3, 0.3, 1.0],
        ground_ambient: [0.2, 0.2, 0.2, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &[],
    });
    assert!(!engine.uses_per_draw_lights(false));
    assert!(engine.uses_per_draw_lights(true));

    engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances)
        .unwrap();
    engine.execute_ssr_pass();
    engine.begin_post_ssr_scene_pass();
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances)
        .unwrap();
    engine.end_post_ssr_scene_pass();
    engine.end_clustered_view();

    engine.begin_env_probe_face(0, [0.0, 0.0, 0.0, 1.0]);
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &instances)
        .unwrap();
    engine.end_env_probe_face();
    engine.present().unwrap();
    let stats_phases = engine.last_flush_stats();
    assert_eq!(stats_phases.draw_calls_3d, 4);
    assert_eq!(stats_phases.instanced_draw_calls_3d, 4);
    assert_eq!(stats_phases.instances_drawn_3d, 64);
    let fb_phases = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        fb_phases, fb_ref,
        "Prepass + SceneHDR + PostSsr1x instanced output must match reference"
    );

    // 4. Shadow CSM instancing parity (`draw_shadow_3d_static_instanced` vs 16 single draws).
    engine.set_reflection_quality(ReflectionQuality::Off);
    engine.set_shadow_quality(ShadowQuality::High);
    let sun_light = LightDesc {
        kind: LightType::Directional,
        position: [0.0; 3],
        direction: [0.0, 0.0, -1.0],
        diffuse: [1.0, 1.0, 1.0, 1.0],
        ambient: [0.0; 4],
        attenuation: [1.0, 0.0, 0.0],
        range: 1000.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        shadow_slot: -1,
        shadow_strength: 0.0,
    };
    let mut csm_cache = CsmCascadeCache::new();
    let plan = csm_cache.plan_frame(&CsmPlanInput {
        quality: ShadowQuality::High,
        map_resolution: engine.effective_shadow_resolution(),
        camera: CsmCameraBasis {
            world_pos: openkor_math::Vec3::new(0.0, 0.0, 20.0),
            right: openkor_math::Vec3::new(1.0, 0.0, 0.0),
            up: openkor_math::Vec3::new(0.0, 1.0, 0.0),
            forward: openkor_math::Vec3::new(0.0, 0.0, -1.0),
            tan_half_x: 0.5,
            tan_half_y: 0.5,
        },
        light_dir: openkor_math::Vec3::new(0.0, 0.0, -1.0),
        is_night: false,
        strength: 1.0,
        fog_end: 500.0,
    });
    let floor_verts = [
        Vertex3D::new(
            [-12.0, -12.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [0.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [12.0, -12.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [1.0, 0.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [12.0, 12.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [1.0, 1.0],
            [0.0, 0.0],
        ),
        Vertex3D::new(
            [-12.0, 12.0, 0.0],
            [0.0, 0.0, 1.0],
            [255; 4],
            [0.0, 1.0],
            [0.0, 0.0],
        ),
    ];
    let shadow_mats: Vec<[f32; 16]> = instances
        .iter()
        .map(|inst| {
            let mut m = inst.world_matrix;
            m[14] = 4.0;
            m
        })
        .collect();
    let mut lit_floor_st = base_state.clone();
    lit_floor_st.lighting_enable = true;
    lit_floor_st.color_vertex = false;
    lit_floor_st.global_ambient = [0.1, 0.1, 0.1, 1.0];
    lit_floor_st.light_count = 1;
    lit_floor_st.lights[0] = sun_light;
    lit_floor_st.semantic_material.flags = SurfaceFlags::RECEIVES_SHADOW;

    // Single-instance shadows
    for &task in plan.cascades.iter().take(plan.active_cascades) {
        engine.begin_shadow_cascade(task.layer, &task.light_view_proj);
        for &m in &shadow_mats {
            let sdesc = ShadowDrawDesc {
                world_matrix: m,
                ..ShadowDrawDesc::default()
            };
            engine
                .draw_shadow_3d_static(&sdesc, static_buf, 0, 6)
                .unwrap();
        }
        engine.end_shadow_cascade();
    }
    engine.set_csm_shadow_uniforms(&plan.uniforms);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&lit_floor_st, &floor_verts, Some(&unit_quad_idx))
        .unwrap();
    engine.present().unwrap();
    let fb_shadow_ref = read_rgba(&mut engine, ReadbackSource::Scene);

    // Instanced shadows
    for &task in plan.cascades.iter().take(plan.active_cascades) {
        engine.begin_shadow_cascade(task.layer, &task.light_view_proj);
        engine
            .draw_shadow_3d_static_instanced(&ShadowDrawDesc::default(), static_buf, 0, 6, &[])
            .unwrap();
        engine
            .draw_shadow_3d_static_instanced(
                &ShadowDrawDesc::default(),
                static_buf,
                0,
                6,
                &shadow_mats,
            )
            .unwrap();
        engine.end_shadow_cascade();
    }
    engine.set_csm_shadow_uniforms(&plan.uniforms);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&lit_floor_st, &floor_verts, Some(&unit_quad_idx))
        .unwrap();
    engine.present().unwrap();
    let stats_shadow_inst = engine.last_flush_stats();
    assert_eq!(
        stats_shadow_inst.instanced_draw_calls_3d,
        plan.active_cascades as u32
    );
    assert_eq!(
        stats_shadow_inst.instances_drawn_3d,
        (plan.active_cascades * 16 + 1) as u32
    );
    let fb_shadow_inst = read_rgba(&mut engine, ReadbackSource::Scene);
    assert_eq!(
        fb_shadow_inst, fb_shadow_ref,
        "draw_shadow_3d_static_instanced must produce byte-identical CSM shadows"
    );

    // 5. Multi-chunk staging flush safety (`90_000` instances > `8 MiB / 96 B = 87_381` cap):
    //    verifies chunked staging + mid-loop flush recovery for both color and shadow instancing.
    let mut big_instances = vec![
        InstanceTransform {
            world_matrix: translate(100.0, 100.0, 0.0),
            tint_rgba: [0.0, 0.0, 0.0, 1.0],
        };
        90_000
    ];
    big_instances[89_999] = InstanceTransform {
        world_matrix: translate(0.0, 0.0, 0.0),
        tint_rgba: [0.2, 0.95, 0.2, 1.0],
    };
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d_static_instanced(&base_state, static_buf, 0, 6, &big_instances)
        .unwrap();
    engine.present().unwrap();
    let stats_big = engine.last_flush_stats();
    assert!(
        stats_big.instanced_draw_calls_3d >= 1 && stats_big.instances_drawn_3d < 90_000,
        "90_000 static instances must split across >= 2 flushes; final flush had {stats_big:?}"
    );
    let fb_big = read_rgba(&mut engine, ReadbackSource::Scene);
    let center = px_rgba(&fb_big, 128, 64, 64);
    assert!(
        center[1] > 180 && center[0] < 100,
        "final chunk's center green quad must render cleanly after mid-call flush: {center:?}"
    );

    // Multi-chunk dynamic instanced + multi-chunk shadow instanced flush recovery.
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d_instanced(
            &base_state,
            &unit_quad_verts,
            Some(&unit_quad_idx),
            &big_instances,
        )
        .unwrap();
    engine.present().unwrap();
    let fb_big_dyn = read_rgba(&mut engine, ReadbackSource::Scene);
    let center_dyn = px_rgba(&fb_big_dyn, 128, 64, 64);
    assert!(
        center_dyn[1] > 180 && center_dyn[0] < 100,
        "final chunk's dynamic instanced green quad must render after mid-call flush: {center_dyn:?}"
    );

    let mut big_shadow_mats = vec![translate(100.0, 100.0, 4.0); 90_000];
    big_shadow_mats[89_999] = translate(0.0, 0.0, 4.0);
    let c0 = plan.cascades[0];
    engine.begin_shadow_cascade(c0.layer, &c0.light_view_proj);
    engine
        .draw_shadow_3d_static_instanced(
            &ShadowDrawDesc::default(),
            static_buf,
            0,
            6,
            &big_shadow_mats,
        )
        .unwrap();
    engine.end_shadow_cascade();
    engine.set_csm_shadow_uniforms(&plan.uniforms);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&lit_floor_st, &floor_verts, Some(&unit_quad_idx))
        .unwrap();
    engine.present().unwrap();
    let fb_big_sh = read_rgba(&mut engine, ReadbackSource::Scene);
    let sh_center = px_rgba(&fb_big_sh, 128, 64, 64);
    let sh_lit = px_rgba(&fb_big_sh, 128, 16, 16);
    assert!(
        sh_lit[0] > 180 && sh_center[0] < 120,
        "final chunk's shadow caster must shadow center after mid-call flush (lit={sh_lit:?}, center={sh_center:?})"
    );
}

#[test]
fn side_mirror_rtt_forward_hemi_preserves_main_pass_and_releases_vram() {
    use openkor_render::{SideMirrorSlot, StageState};
    let mut engine = new_test_engine_msaa(128, 128, 4);
    let baseline_vram = engine.estimated_target_vram_bytes();
    assert!(!engine.has_side_mirror_targets());
    assert!(
        engine
            .side_mirror_texture_id(SideMirrorSlot::Left)
            .is_none()
    );

    // Render left (64x128 portrait, bright cyan) and right (96x64 landscape, bright orange)
    // side-mirror RTTs using `ForwardHemi`, then render a main 4x MSAA scene pass sampling the
    // left mirror RTT on the left half and the right mirror RTT on the right half.
    let id_mat = StageState::identity_matrix();
    let hemi = ForwardHemiViewDesc {
        sky_ambient: [1.0, 1.0, 1.0, 1.0],
        ground_ambient: [1.0, 1.0, 1.0, 1.0],
        hemi_up: [0.0, 0.0, 1.0],
        directional_lights: &[],
        local_lights: &[],
    };
    let mut mirror_st = Draw3DState {
        is_rhw: false,
        has_diffuse: true,
        has_normal: true,
        lighting_enable: true,
        z_enable: true,
        z_write_enable: true,
        z_func: CompareFunc::LessEqual,
        cull_mode: CullMode::None,
        primitive: PrimitiveType::TriangleList,
        world_matrix: id_mat,
        view_matrix: id_mat,
        proj_matrix: id_mat,
        material: MaterialDesc {
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [1.0, 1.0, 1.0, 1.0],
            ..MaterialDesc::default()
        },
        ..Default::default()
    };
    mirror_st.stages[0].color_op = 2;
    mirror_st.stages[0].color_arg1 = 0;

    let make_ndc_quad = |z: f32, color: [f32; 4]| -> [Vertex3D; 6] {
        let rgba = rgba_u8(color);
        let v = |x: f32, y: f32| Vertex3D {
            pos: [x, y, z],
            normal: [0.0, 0.0, 1.0],
            color: rgba,
            ..Default::default()
        };
        [
            v(-1.0, -1.0),
            v(1.0, -1.0),
            v(1.0, 1.0),
            v(-1.0, -1.0),
            v(1.0, 1.0),
            v(-1.0, 1.0),
        ]
    };

    // Left mirror RTT: 64x128 cyan quad (z=0.5 occluding red z=0.8 under Reversed-Z).
    engine.begin_forward_hemi_view(&hemi);
    engine.begin_side_mirror_pass(SideMirrorSlot::Left, 64, 128, [0.0, 0.0, 0.0, 1.0]);
    mirror_st.pixel_viewport = PixelViewport::full(64, 128);
    mirror_st.logical_viewport = LogicalViewport::new(0.0, 0.0, 64.0, 128.0);
    mirror_st.material.ambient = [0.0, 0.9, 0.9, 1.0];
    mirror_st.material.diffuse = [0.0, 0.9, 0.9, 1.0];
    engine
        .draw_3d(&mirror_st, &make_ndc_quad(0.5, [1.0, 1.0, 1.0, 1.0]), None)
        .unwrap();
    mirror_st.material.ambient = [1.0, 0.0, 0.0, 1.0];
    mirror_st.material.diffuse = [1.0, 0.0, 0.0, 1.0];
    engine
        .draw_3d(&mirror_st, &make_ndc_quad(0.8, [1.0, 1.0, 1.0, 1.0]), None)
        .unwrap();
    engine.end_side_mirror_pass();

    // Right mirror RTT: 96x64 landscape orange quad.
    engine.begin_side_mirror_pass(SideMirrorSlot::Right, 96, 64, [0.0, 0.0, 0.0, 1.0]);
    mirror_st.pixel_viewport = PixelViewport::full(96, 64);
    mirror_st.logical_viewport = LogicalViewport::new(0.0, 0.0, 96.0, 64.0);
    mirror_st.material.ambient = [0.95, 0.45, 0.05, 1.0];
    mirror_st.material.diffuse = [0.95, 0.45, 0.05, 1.0];
    engine
        .draw_3d(&mirror_st, &make_ndc_quad(0.5, [1.0, 1.0, 1.0, 1.0]), None)
        .unwrap();
    engine.end_side_mirror_pass();
    engine.end_forward_hemi_view();

    let left_tex = engine
        .side_mirror_texture_id(SideMirrorSlot::Left)
        .expect("left side mirror TextureId allocated");
    let right_tex = engine
        .side_mirror_texture_id(SideMirrorSlot::Right)
        .expect("right side mirror TextureId allocated");
    assert_eq!(engine.texture_info(left_tex), Some((64, 128, 1, false)));
    assert_eq!(engine.texture_info(right_tex), Some((96, 64, 1, false)));
    assert_eq!(
        engine.texture_format(left_tex),
        Some(wgpu::TextureFormat::Rgba8UnormSrgb)
    );
    let expected_mirror_vram = (64 * 128 + 96 * 64) * 16;
    assert_eq!(
        engine.estimated_target_vram_bytes(),
        baseline_vram + expected_mirror_vram
    );

    // Main 4x MSAA scene pass sampling both resolved mirror textures via unlit 3D quads.
    let mut main_view = id_mat;
    main_view[12] = 42.0;
    engine.set_primary_camera_matrices(&main_view, &id_mat);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let mut quad_st = Draw3DState {
        is_rhw: false,
        has_diffuse: false,
        has_normal: false,
        lighting_enable: false,
        z_enable: false,
        z_write_enable: false,
        z_func: CompareFunc::Always,
        cull_mode: CullMode::None,
        primitive: PrimitiveType::TriangleList,
        world_matrix: id_mat,
        view_matrix: id_mat,
        proj_matrix: id_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        ..Default::default()
    };
    quad_st.stages[0].color_op = 2; // SELECTARG1
    quad_st.stages[0].color_arg1 = 2; // TEXTURE
    let uv_quad = |x0: f32, x1: f32| -> [Vertex3D; 6] {
        let v = |x: f32, y: f32, u: f32, v_coord: f32| Vertex3D {
            pos: [x, y, 0.5],
            uv0: [u, v_coord],
            color: [255, 255, 255, 255],
            ..Default::default()
        };
        [
            v(x0, -1.0, 0.0, 1.0),
            v(x1, -1.0, 1.0, 1.0),
            v(x1, 1.0, 1.0, 0.0),
            v(x0, -1.0, 0.0, 1.0),
            v(x1, 1.0, 1.0, 0.0),
            v(x0, 1.0, 0.0, 0.0),
        ]
    };
    quad_st.stages[0].texture = left_tex;
    engine.draw_3d(&quad_st, &uv_quad(-1.0, 0.0), None).unwrap();
    quad_st.stages[0].texture = right_tex;
    engine.draw_3d(&quad_st, &uv_quad(0.0, 1.0), None).unwrap();
    engine.present().unwrap();

    // Main 4x MSAA scene pass must remain unbroken (`scene_passes == 1`).
    let stats = engine.last_flush_stats();
    assert_eq!(stats.scene_passes, 1);

    let fb = read_rgba(&mut engine, ReadbackSource::Scene);
    let left_px = px_rgba(&fb, 128, 32, 64);
    let right_px = px_rgba(&fb, 128, 96, 64);
    assert!(
        left_px[0] < 40 && left_px[1] > 180 && left_px[2] > 180,
        "left mirror RTT must resolve cyan and preserve Reversed-Z occlusion: {left_px:?}"
    );
    assert!(
        right_px[0] > 180 && right_px[1] > 70 && right_px[1] < 180 && right_px[2] < 60,
        "right mirror RTT must resolve orange: {right_px:?}"
    );

    // Teardown releases all VRAM and invalidates mirror texture handles.
    engine.clear_side_mirror_targets();
    assert!(!engine.has_side_mirror_targets());
    assert!(
        engine
            .side_mirror_texture_id(SideMirrorSlot::Left)
            .is_none()
    );
    assert!(engine.texture_info(left_tex).is_none());
    assert!(engine.texture_info(right_tex).is_none());
    assert_eq!(engine.estimated_target_vram_bytes(), baseline_vram);
}

#[test]
fn dev_pass_bypass_preserves_targets_and_resource_stats_accumulate_multi_flush() {
    let mut engine = new_test_engine(128, 128);
    engine.set_reflection_quality(ReflectionQuality::High);
    engine.set_ao_enabled(true);
    engine.set_bloom_enabled(true);
    engine.set_fxaa_enabled(true);
    engine.set_surface_wetness(1.0, 1.0, 0.0);

    let id_mat = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let tri = [
        Vertex3D {
            pos: [-0.8, -0.8, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [220, 220, 220, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.8, -0.8, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [220, 220, 220, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.0, 0.8, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [220, 220, 220, 255],
            ..Default::default()
        },
    ];
    let st = Draw3DState {
        has_normal: true,
        lighting_enable: false,
        z_enable: true,
        z_write_enable: true,
        z_func: CompareFunc::LessEqual,
        cull_mode: CullMode::None,
        primitive: PrimitiveType::TriangleList,
        world_matrix: id_mat,
        view_matrix: id_mat,
        proj_matrix: id_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        ..Default::default()
    };

    // Frame 1 (normal, multi-flush): allocates AO/SSR/Bloom targets and records passes.
    assert!(engine.begin_prepass());
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.end_prepass();
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.1, 0.2, 1.0], 1.0, None);
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.flush(); // mid-frame flush #1
    engine.execute_ssr_pass();
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.present().unwrap(); // final flush #2

    assert!(engine.has_prepass_targets());
    assert!(engine.has_ao_targets());
    assert!(engine.has_ssr_targets());
    let stats_normal = engine.last_frame_resource_stats();
    assert!(stats_normal.flush_count >= 2);
    assert!(stats_normal.frame_pass_stats.draw_calls_3d >= 3);
    assert!(stats_normal.staged_vertex_bytes_frame > 0);
    assert!(stats_normal.estimated_target_vram_bytes > 0);
    assert_eq!(stats_normal.scene_dims, (128, 128));
    let normal_labels: Vec<String> = engine
        .completed_frame_timings()
        .iter()
        .map(|p| p.label.clone())
        .collect();
    assert!(
        normal_labels.iter().any(|l| l == "GTAO"),
        "{normal_labels:?}"
    );
    assert!(
        normal_labels.iter().any(|l| l == "SSR"),
        "{normal_labels:?}"
    );
    assert!(
        normal_labels.iter().any(|l| l == "Bloom"),
        "{normal_labels:?}"
    );
    assert!(
        normal_labels.iter().any(|l| l == "FXAA"),
        "{normal_labels:?}"
    );

    // Frame 2 (all 4 bypassed): targets stay allocated, bypassed passes do not run.
    let vram_before = engine.estimated_target_vram_bytes();
    engine.set_dev_pass_bypass(DevRenderPassBypass {
        disable_gtao: true,
        disable_ssr: true,
        disable_bloom: true,
        disable_fxaa: true,
        ssr_only: false,
    });
    assert!(!engine.effective_prepass_active());
    assert!(!engine.effective_ao_active());
    assert!(!engine.effective_ssr_active());
    assert!(!engine.effective_bloom_active());
    assert!(!engine.effective_fxaa_active());
    assert!(!engine.begin_prepass());
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.1, 0.2, 1.0], 1.0, None);
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.execute_ssr_pass();
    engine.present().unwrap();

    assert!(engine.has_prepass_targets());
    assert!(engine.has_ao_targets());
    assert!(engine.has_ssr_targets());
    assert_eq!(engine.estimated_target_vram_bytes(), vram_before);
    let bypass_labels: Vec<String> = engine
        .completed_frame_timings()
        .iter()
        .map(|p| p.label.clone())
        .collect();
    assert!(
        !bypass_labels.iter().any(|l| l == "GTAO"),
        "{bypass_labels:?}"
    );
    assert!(
        !bypass_labels.iter().any(|l| l == "SSR"),
        "{bypass_labels:?}"
    );
    assert!(
        !bypass_labels.iter().any(|l| l == "Bloom"),
        "{bypass_labels:?}"
    );
    assert!(
        !bypass_labels.iter().any(|l| l == "FXAA"),
        "{bypass_labels:?}"
    );
}

#[test]
fn dry_wet_ssr_frame_predicates_preserve_targets_and_reset_history_without_prepass() {
    if cfg!(target_os = "android") {
        return;
    }
    let Ok(mut engine) = RenderEngine::new_offscreen(RenderConfig {
        width: 128,
        height: 128,
        msaa_samples: 4,
        ..RenderConfig::default()
    }) else {
        return;
    };
    engine.set_reflection_quality(ReflectionQuality::High);
    engine.set_ao_enabled(false);
    engine.set_surface_wetness(0.0, 0.0, 0.0);

    let vram_initial = engine.estimated_target_vram_bytes();
    assert!(engine.desktop_ssr_active());
    assert!(engine.has_ssr_targets());
    // Dry + AO off + debug Off -> both per-frame predicates are false while targets stay allocated.
    assert!(!engine.effective_ssr_frame_active());
    assert!(!engine.effective_prepass_frame_active());

    let id_mat = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let tri = [
        Vertex3D {
            pos: [-0.8, -0.8, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [220, 220, 220, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.8, -0.8, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [220, 220, 220, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.0, 0.8, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [220, 220, 220, 255],
            ..Default::default()
        },
    ];
    let st = Draw3DState {
        has_normal: true,
        lighting_enable: false,
        z_enable: true,
        z_write_enable: true,
        z_func: CompareFunc::LessEqual,
        cull_mode: CullMode::None,
        primitive: PrimitiveType::TriangleList,
        world_matrix: id_mat,
        view_matrix: id_mat,
        proj_matrix: id_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        ..Default::default()
    };

    // Frame 1: wet (`wetness = 0.9`) -> SSR runs and marks temporal history valid.
    engine.set_surface_wetness(0.9, 0.9, 1.0);
    assert!(engine.effective_ssr_frame_active());
    assert!(engine.effective_prepass_frame_active());
    assert!(engine.begin_prepass());
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.end_prepass();
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.1, 0.2, 1.0], 1.0, None);
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.execute_ssr_pass();
    engine.present().unwrap();
    assert!(engine.ssr_history_valid());
    assert_eq!(engine.last_present_acquire_ms(), 0.0);
    assert_eq!(engine.estimated_target_vram_bytes(), vram_initial);

    // Frame 2: dry (`wetness = 0.0`, AO off) -> takes single-pass TBDR without Prepass or SSR,
    // yet `set_surface_wetness(0.0, ..)` clears `ssr_history_valid` automatically.
    engine.set_surface_wetness(0.0, 0.0, 2.0);
    assert!(!engine.effective_ssr_frame_active());
    assert!(!engine.effective_prepass_frame_active());
    assert!(
        !engine.ssr_history_valid(),
        "wet -> dry transition must reset ssr_history_valid even when AO is off and Prepass/SSR do not run"
    );
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.1, 0.2, 1.0], 1.0, None);
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.present().unwrap();
    assert!(engine.has_ssr_targets());
    assert_eq!(engine.estimated_target_vram_bytes(), vram_initial);

    // Frame 3: dry with AO enabled -> Prepass runs, SSR stays skipped, `finish_prepass_frame_without_ssr`
    // clears prepass/AO readiness without closing the MSAA ScenePass.
    engine.set_ao_enabled(true);
    assert!(engine.effective_prepass_frame_active());
    assert!(!engine.effective_ssr_frame_active());
    assert!(engine.begin_prepass());
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.end_prepass();
    engine.clear(ClearFlags::COLOR, [0.1, 0.1, 0.2, 1.0], 1.0, None);
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.finish_prepass_frame_without_ssr();
    engine.draw_3d(&st, &tri, None).unwrap();
    engine.present().unwrap();
    let dry_ao_labels: Vec<&str> = engine
        .completed_frame_timings()
        .iter()
        .map(|p| p.label.as_str())
        .collect();
    assert!(dry_ao_labels.contains(&"Prepass") && dry_ao_labels.contains(&"GTAO"));
    assert!(!dry_ao_labels.contains(&"SSR") && !dry_ao_labels.contains(&"PostSsr1x"));

    // Frame 4: dry `Normals` and `SSRConfidence` debug views re-activate `effective_ssr_frame_active()`.
    engine.set_ao_enabled(false);
    engine.set_render_debug_view(RenderDebugView::Normals);
    assert!(engine.effective_ssr_frame_active());
    assert!(engine.effective_prepass_frame_active());
    engine.set_render_debug_view(RenderDebugView::SSRConfidence);
    assert!(engine.effective_ssr_frame_active());
    engine.set_render_debug_view(RenderDebugView::Off);
    assert!(!engine.effective_ssr_frame_active());
    assert!(engine.has_ssr_targets());
}

#[test]
fn overexposure_tiled_debug_mask_ssr_only_and_magenta_clear_mode() {
    let cfg = RenderConfig {
        width: 128,
        height: 128,
        msaa_samples: 1,
        ..RenderConfig::default()
    };
    let mut engine = RenderEngine::new_offscreen(cfg).expect("offscreen RenderEngine");
    engine.set_reflection_quality(ReflectionQuality::High);
    engine.set_bloom_enabled(true);
    engine.set_fxaa_enabled(true);

    let id_mat = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let full_quad = |z: f32, col: [u8; 4]| -> [Vertex3D; 6] {
        let v = |x, y| Vertex3D {
            pos: [x, y, z],
            normal: [0.0, 0.0, 1.0],
            color: col,
            ..Default::default()
        };
        [
            v(-1.0, -1.0),
            v(1.0, -1.0),
            v(1.0, 1.0),
            v(-1.0, -1.0),
            v(1.0, 1.0),
            v(-1.0, 1.0),
        ]
    };
    let read_px = |eng: &mut RenderEngine, x: u32, y: u32| -> [u8; 4] {
        let mut rgba = vec![0u8; 128 * 128 * 4];
        eng.readback(
            ReadbackSource::Scene,
            None,
            &mut rgba,
            128,
            128,
            128 * 4,
            ReadbackFormat::Rgba8,
        )
        .expect("readback");
        let idx = ((y * 128 + x) * 4) as usize;
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    };

    // 1. Overexposure (`10`) preserves Pass-5 `POST_FLAG_BLOOM_ACTIVE` emissive gain (> 1.0)
    // and maps linear HDR peaks to distinct grayscale (<1), yellow (1..2), orange (2..4),
    // red (4..8), and violet (>8) bands.
    engine.set_render_debug_view(RenderDebugView::Overexposure);
    assert!(!engine.effective_bloom_active());
    assert!(engine.effective_bloom_emissive_gain_active());

    let mut st_em = Draw3DState {
        has_normal: true,
        lighting_enable: false,
        z_enable: true,
        z_write_enable: true,
        z_func: CompareFunc::LessEqual,
        cull_mode: CullMode::None,
        primitive: PrimitiveType::TriangleList,
        world_matrix: id_mat,
        view_matrix: id_mat,
        proj_matrix: id_mat,
        pixel_viewport: PixelViewport::full(128, 128),
        logical_viewport: LogicalViewport::new(0.0, 0.0, 128.0, 128.0),
        ..Default::default()
    };
    st_em.semantic_material.flags = SurfaceFlags::EMISSIVE;

    // Peak = 0.5 -> grayscale (R == G == B)
    st_em.semantic_material.emissive_gain = 1.0;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st_em, &full_quad(0.5, [140, 140, 140, 255]), None)
        .unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    let p_lo = read_px(&mut engine, 64, 64);
    assert!(
        (p_lo[0] as i32 - p_lo[1] as i32).abs() <= 2
            && (p_lo[1] as i32 - p_lo[2] as i32).abs() <= 2,
        "peak <= 1.0 should render grayscale, got {p_lo:?}"
    );

    // Peak = 6.0 (white * emissive_gain 6.0) -> red band (high R, low G, low B)
    st_em.semantic_material.emissive_gain = 6.0;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st_em, &full_quad(0.5, [255, 255, 255, 255]), None)
        .unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    let p_red = read_px(&mut engine, 64, 64);
    assert!(
        p_red[0] > 200 && p_red[1] < 60 && p_red[2] < 60,
        "peak in 4..8 should render red overexposure band, got {p_red:?}"
    );

    // 2. 2-tile RenderDebugMask (`Normals | Overexposure`): left half renders +Z normal blue
    // (`(0.5, 0.5, 1.0)`), right half renders Overexposure red band in a single pass.
    engine.set_render_debug_mask(
        RenderDebugView::Normals.bit() | RenderDebugView::Overexposure.bit(),
    );
    assert_eq!(engine.render_debug_tiles().count, 2);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st_em, &full_quad(0.5, [255, 255, 255, 255]), None)
        .unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    let left_tile = read_px(&mut engine, 24, 64);
    let right_tile = read_px(&mut engine, 104, 64);
    assert!(
        left_tile[2] > 200 && right_tile[0] > 200 && right_tile[2] < 60,
        "2-tile split mismatch: left(Normals)={left_tile:?} right(Overexposure)={right_tile:?}"
    );

    // 3. 4-tile RenderDebugMask (`LinearDepth | PuddleMask | Normals | Overexposure`) renders
    // without validation error and preserves distinct quadrant outputs.
    engine.set_render_debug_mask(
        RenderDebugView::LinearDepth.bit()
            | RenderDebugView::PuddleMask.bit()
            | RenderDebugView::Normals.bit()
            | RenderDebugView::Overexposure.bit(),
    );
    assert_eq!(engine.render_debug_tiles().count, 4);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st_em, &full_quad(0.5, [255, 255, 255, 255]), None)
        .unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    let br_tile = read_px(&mut engine, 104, 104);
    assert!(
        br_tile[0] > 200 && br_tile[2] < 60,
        "4-tile bottom-right Overexposure mismatch: {br_tile:?}"
    );

    // 4. `ssr_only` at `render_debug_mask == 0` suppresses EnvProbe cubemap fallback on water.
    engine.set_render_debug_mask(0);
    // Paint a bright white EnvProbe cubemap on all 6 faces.
    for face in 0..6u8 {
        engine.begin_env_probe_face(face, [1.0, 1.0, 1.0, 1.0]);
        engine.end_env_probe_face();
    }
    engine.flush();

    let mut st_water = st_em.clone();
    st_water.semantic_material.flags = SurfaceFlags::IS_WATER;
    st_water.semantic_material.emissive_gain = 0.0;
    engine.set_dev_pass_bypass(DevRenderPassBypass::default());
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st_water, &full_quad(0.5, [20, 40, 60, 255]), None)
        .unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    let water_with_env = read_px(&mut engine, 64, 64);

    engine.set_dev_pass_bypass(DevRenderPassBypass {
        ssr_only: true,
        ..DevRenderPassBypass::default()
    });
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine
        .draw_3d(&st_water, &full_quad(0.5, [20, 40, 60, 255]), None)
        .unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    let water_ssr_only = read_px(&mut engine, 64, 64);
    assert!(
        water_ssr_only[0] + 10 < water_with_env[0],
        "ssr_only must suppress bright EnvProbe reflection fallback: with_env={water_with_env:?} ssr_only={water_ssr_only:?}"
    );
    engine.set_dev_pass_bypass(DevRenderPassBypass::default());

    // 5. `--magenta` clear mode: overrides main HDR clear to unbled vivid magenta (suppressing
    // Bloom & FXAA), increments `color_clears`, and restores normal black clear when disabled.
    engine.set_magenta_clear_mode(true);
    assert!(!engine.effective_bloom_active());
    assert!(!engine.effective_fxaa_active());
    let left_half_quad = [
        Vertex3D {
            pos: [-1.0, -1.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [40, 180, 40, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.0, -1.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [40, 180, 40, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.0, 1.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [40, 180, 40, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [-1.0, -1.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [40, 180, 40, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [0.0, 1.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [40, 180, 40, 255],
            ..Default::default()
        },
        Vertex3D {
            pos: [-1.0, 1.0, 0.5],
            normal: [0.0, 0.0, 1.0],
            color: [40, 180, 40, 255],
            ..Default::default()
        },
    ];
    let mut st_plain = st_em;
    st_plain.semantic_material.flags = SurfaceFlags::NONE;
    st_plain.semantic_material.emissive_gain = 0.0;
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&st_plain, &left_half_quad, None).unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    assert!(engine.last_flush_stats().color_clears >= 1);
    let covered = read_px(&mut engine, 32, 64);
    let untouched = read_px(&mut engine, 96, 64);
    assert!(
        untouched[0] >= 250 && untouched[1] <= 5 && untouched[2] >= 250,
        "untouched pixel under magenta clear mode must be unbled magenta, got {untouched:?}"
    );
    assert!(
        covered[1] > 100 && covered[0] < 40 && covered[2] < 40,
        "covered pixel must keep normal green shading without magenta bloom halo, got {covered:?}"
    );

    engine.set_magenta_clear_mode(false);
    assert!(engine.effective_bloom_active());
    assert!(engine.effective_fxaa_active());
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    engine.draw_3d(&st_plain, &left_half_quad, None).unwrap();
    engine.resolve_hdr_to_ldr();
    engine.flush();
    let restored = read_px(&mut engine, 96, 64);
    assert!(
        restored[0] <= 5 && restored[1] <= 5 && restored[2] <= 5,
        "disabling magenta clear mode must restore black clear, got {restored:?}"
    );
}
