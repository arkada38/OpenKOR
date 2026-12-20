//! Deterministic offscreen `wgpu` golden pixel integration tests for Stage 4c-3b:
//! `openkor-formats` GPU uploads (`SceneAssetBank`), direct `openkor-scene` -> `openkor-render`
//! submission (3D batches, sprites, backdrops, sky domes, mirrors), world emitters
//! (`TerrainRenderer`, `MarineRenderer`, `WeatherVisuals`, `VehicleVisuals`), and
//! retail asset byte-identical determinism checks.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use openkor_formats::b3d::{
    B3dFaceVertex, B3dFile, B3dHeader, B3dMeshFaces, B3dNode, B3dNodeData, B3dPolyFace,
    B3dVertexAttr, B3dVertexKey,
};
use openkor_formats::font::SftFont;
use openkor_formats::msk::{MskFormat, MskImage};
use openkor_formats::plm::{Palette256, rgb888_to_rgb565};
use openkor_formats::scene_res::parse_material_spec;
use openkor_formats::txr::{TxrImage, TxrMipLevel, TxrPixelFormat};
use openkor_math::{Mat3x4, Vec3};
use openkor_render::{
    BackdropTexture, ClearFlags, FrameRenderParams, MarineRenderer, MaskTexture, ReadbackFormat,
    ReadbackSource, RenderConfig, RenderEngine, SceneAssetBank, SceneSubmitter, ScissorRect,
    TERRAIN_GRID_BOUNDS, TERRAIN_SPLIT_HEIGHT, TerrainRenderer, TextureId, VehicleInstancePose,
    VehicleVisuals, WeatherPreset, WeatherVisuals, WorldEmitterCamera, build_perspective_proj,
    find_best_rooms_for_point, upload_msk, upload_sft_atlas, upload_txr,
};
use openkor_scene::{
    BackdropBandColor, BackdropFillBand, BackdropSliceCmd, BackdropStrip, ClusterId,
    CompiledSceneFrame, DrawCompileOptions, NodeId, PortalViewState, SceneGraph, SceneLightDesc,
    SceneLightType, ScopedFogAmbient, Sprite2DDrawCmd, VisibilityCamera, collect_visible,
    compile_scene_draws_with_lights,
};
use openkor_terrain::{TILE_CELLS, TerrainCell};
use openkor_vfs::HostFs;

// Serialize offscreen GPU tests in-process (Lavapipe LLVM JIT safety).
static GOLDEN_GPU_LOCK: Mutex<()> = Mutex::new(());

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

fn new_engine(w: u32, h: u32) -> LockedEngine {
    let guard = GOLDEN_GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let engine = RenderEngine::new_offscreen(RenderConfig {
        width: w,
        height: h,
        force_fallback_adapter: false,
        vsync: false,
        msaa_samples: 1,
        render_scale: 1.0,
        ..RenderConfig::default()
    })
    .expect("offscreen wgpu engine must initialize");
    LockedEngine {
        engine,
        _guard: guard,
    }
}

fn read_rgba(engine: &mut RenderEngine) -> Vec<u8> {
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
        .expect("RGBA8 readback must succeed");
    out
}

fn px(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let off = ((y * w + x) * 4) as usize;
    [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
}

fn distinct_color_buckets(rgba: &[u8]) -> usize {
    let mut seen = std::collections::BTreeSet::new();
    for c in rgba.as_chunks::<4>().0 {
        // Quantize to 4 bits/channel to measure true visual variety without noise sensitivity.
        seen.insert((c[0] >> 4, c[1] >> 4, c[2] >> 4));
    }
    seen.len()
}

fn retail_game_dir() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("OPENKOR_GAME_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("ENV").join("ap.b3d").is_file() {
            return Some(p);
        }
    }
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("game");
    p.join("ENV").join("ap.b3d").is_file().then_some(p)
}

#[test]
fn formats_upload_colorkey_cutout_msk_sft_backdrop_and_cluster_unload() {
    let mut engine = new_engine(160, 120);
    let mut assets = SceneAssetBank::new();
    let mut submitter = SceneSubmitter::new();
    let clu = ClusterId(0);

    // 1. Upload same RGB565 texture twice: opaque (None) vs colorkeyed (Some(green_key)).
    let green_key = rgb888_to_rgb565([0, 255, 0]);
    let red_px = rgb888_to_rgb565([255, 0, 0]);
    let mut txr_data = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            let p = if x < 2 && y < 4 { green_key } else { red_px };
            txr_data.extend_from_slice(&p.to_le_bytes());
        }
    }
    let txr = TxrImage {
        width: 4,
        height: 4,
        format: TxrPixelFormat::Rgb565,
        palette: None,
        mips: vec![TxrMipLevel {
            width: 4,
            height: 4,
            data: txr_data,
        }],
    };
    let id_opaque = upload_txr(&mut engine, TextureId::INVALID, &txr, None, true).unwrap();
    let id_cutout =
        upload_txr(&mut engine, TextureId::INVALID, &txr, Some(green_key), true).unwrap();
    assert_ne!(id_opaque, id_cutout);
    assert!(!engine.texture_info(id_opaque).unwrap().3);
    assert_eq!(engine.texture_info(id_cutout).unwrap(), (4, 4, 1, true));
    assets.insert_texture_override(clu, 0, None, id_opaque);
    assets.insert_texture_override(clu, 0, Some(green_key), id_cutout);

    // 2. Upload RLE `.msk` (left 2 cols skipped, right 2 cols opaque blue) and verify sprite blit.
    let mut pal = Palette256::default_retail();
    pal.rgb[7] = [0, 0, 255];
    let mut rle = Vec::new();
    for _row in 0..4 {
        rle.push(0x80 | 2); // skip 2
        rle.push(2); // copy 2
        rle.push(7);
        rle.push(7);
    }
    let msk = MskImage {
        width: 4,
        height: 4,
        format: MskFormat::Mask,
        rle_data: rle,
    };
    let mask_tex = upload_msk(&mut engine, TextureId::INVALID, &msk, Some(&pal), true).unwrap();
    assets.insert_mask_override(
        clu,
        0,
        MaskTexture {
            texture: mask_tex,
            width: 4,
            height: 4,
        },
    );

    // 3. Upload 1-bit `.sft` font atlas.
    let sft = SftFont {
        first_char: 65,
        last_char: 66,
        default_width: 8,
        height: 8,
        is_proportional: false,
        widths: vec![8, 8],
        row_stride: 1,
        glyphs: vec![0xFF; 16],
    };
    let (sft_id, aw, ah) = upload_sft_atlas(&mut engine, TextureId::INVALID, &sft).unwrap();
    assert!(sft_id.is_valid() && aw == 128 && ah == 8);
    engine.destroy_texture(sft_id);

    // Regression (#8): truncated `SftFont` glyph buffer must return Err without panicking.
    let bad_sft = SftFont {
        glyphs: vec![0xFF; 4],
        ..sft
    };
    assert!(upload_sft_atlas(&mut engine, TextureId::INVALID, &bad_sft).is_err());

    // 4. Submit `BackdropStrip` (top red RGB565 band, middle yellow texture slice, bottom sampled blue).
    let mut back_data = Vec::new();
    let yellow_px = rgb888_to_rgb565([255, 255, 0]);
    for _ in 0..4 {
        back_data.extend_from_slice(&yellow_px.to_le_bytes());
    }
    let back_txr = TxrImage {
        width: 2,
        height: 2,
        format: TxrPixelFormat::Rgb565,
        palette: None,
        mips: vec![TxrMipLevel {
            width: 2,
            height: 2,
            data: back_data,
        }],
    };
    let back_id = upload_txr(&mut engine, TextureId::INVALID, &back_txr, None, false).unwrap();
    assets.insert_backdrop_override(
        clu,
        0,
        BackdropTexture {
            texture: back_id,
            width: 2,
            height: 2,
            top_left_rgb: [255, 0, 0],
            bottom_left_rgb: [0, 0, 255],
        },
    );

    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let strip = BackdropStrip {
        top_band: Some(BackdropFillBand {
            rect: [0, 0, 159, 39],
            color: BackdropBandColor::Explicit(i32::from(red_px)),
        }),
        slices: vec![BackdropSliceCmd {
            src_rect: [0, 0, 1, 2],
            dst_x: 0,
            dst_y: 40,
        }],
        bottom_band: Some(BackdropFillBand {
            rect: [0, 42, 159, 120],
            color: BackdropBandColor::SampleBottomLeft,
        }),
    };
    submitter
        .submit_backdrop(
            &mut engine,
            &mut assets,
            clu,
            0,
            &[strip],
            (160, 120),
            ScissorRect {
                x: 0,
                y: 0,
                width: 160,
                height: 120,
            },
            None,
        )
        .unwrap();

    // Also draw unscaled 4x4 sprite at (10, 10) over red top band: left 2 px must stay red (transparent),
    // right 2 px must turn blue!
    let graph = SceneGraph::new();
    let vis = collect_visible(
        &graph,
        NodeId(0),
        &VisibilityCamera {
            viewport_width: 160,
            viewport_height: 120,
            ..VisibilityCamera::default()
        },
    );
    let spr_frame = CompiledSceneFrame {
        batches: Vec::new(),
        sprites_2d: vec![Sprite2DDrawCmd {
            cluster: clu,
            node: NodeId(0),
            view_idx: 0,
            mask_or_bitmap_idx: 0,
            px: 10,
            py: 10,
            scale_fp16: 12345, // must be ignored (unscaled 4x4 hardware blit)
        }],
    };
    submitter
        .submit_compiled_frame(
            &mut engine,
            &mut assets,
            &graph,
            &vis,
            &spr_frame,
            &FrameRenderParams::full_target(160, 120),
            None,
        )
        .unwrap();

    // Regression (#4): 2D sprite inside a narrowed right-half portal `[80..160, 0..120]` at
    // `spr.px = 90, spr.py = 10` must land un-squashed at screen x = [90..94) (left 2 skipped = red,
    // right 2 opaque = blue), NOT jumped/squashed!
    let mut portal_vis = collect_visible(
        &graph,
        NodeId(0),
        &VisibilityCamera {
            viewport_width: 160,
            viewport_height: 120,
            ..VisibilityCamera::default()
        },
    );
    let mut narrowed = PortalViewState::from_camera(&VisibilityCamera {
        viewport_width: 160,
        viewport_height: 120,
        ..VisibilityCamera::default()
    });
    narrowed.narrowed_portal = true;
    narrowed.viewport = [80i64 << 20, 0, 40i64 << 20, 60i64 << 20];
    portal_vis.views.push(narrowed);
    let portal_spr = CompiledSceneFrame {
        batches: Vec::new(),
        sprites_2d: vec![Sprite2DDrawCmd {
            cluster: clu,
            node: NodeId(0),
            view_idx: 1,
            mask_or_bitmap_idx: 0,
            px: 90,
            py: 10,
            scale_fp16: 0,
        }],
    };
    submitter
        .submit_compiled_frame(
            &mut engine,
            &mut assets,
            &graph,
            &portal_vis,
            &portal_spr,
            &FrameRenderParams::full_target(160, 120),
            None,
        )
        .unwrap();

    let rgba = read_rgba(&mut engine);
    // In-world HDR 2D sprites/backdrops resolve via `ResolveLinear` (`k = 0.95`):
    // `1.0` linear maps to `0.975` linear = `252/255` sRGB.
    assert_eq!(
        px(&rgba, 160, 10, 11),
        [252, 0, 0, 255],
        "skipped mask left stays red"
    );
    assert_eq!(
        px(&rgba, 160, 13, 11),
        [0, 0, 252, 255],
        "opaque mask right turns blue"
    );
    assert_eq!(
        px(&rgba, 160, 90, 11),
        [252, 0, 0, 255],
        "narrowed portal sprite left stays red"
    );
    assert_eq!(
        px(&rgba, 160, 93, 11),
        [0, 0, 252, 255],
        "narrowed portal sprite right must land un-squashed at x=93"
    );
    assert_eq!(
        px(&rgba, 160, 1, 41),
        [252, 252, 0, 255],
        "backdrop slice yellow"
    );
    assert_eq!(
        px(&rgba, 160, 80, 100),
        [0, 0, 252, 255],
        "bottom sampled band blue"
    );

    assert_eq!(assets.cached_texture_count(), 4);
    assets.unload_cluster(&mut engine, clu);
    assert_eq!(assets.cached_texture_count(), 0);
    assert!(engine.texture_info(id_opaque).is_none());
    assert!(engine.texture_info(id_cutout).is_none());
}

#[test]
fn scene_submit_lit_cutout_mirror_pass_and_byte_exact_determinism() {
    let mut engine = new_engine(160, 120);
    let mut assets = SceneAssetBank::new();
    let mut submitter = SceneSubmitter::new();

    // Build a synthetic room with a bright red wall IN FRONT (+Y = +10) and a bright green wall BEHIND (-Y = -10).
    let mut pal = Palette256::default_retail();
    pal.rgb[5] = [255, 0, 0];
    pal.rgb[6] = [0, 255, 0];
    assets.set_base_palette(pal);

    let add_wall = |name: &str, y: f32, normal_y: f32, mat_idx: i32, x0: f32, x1: f32| {
        let verts = if normal_y < 0.0 {
            // Facing -Y (toward origin from +Y)
            vec![
                B3dVertexKey {
                    pos: [x0, y, -4.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
                B3dVertexKey {
                    pos: [x1, y, -4.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
                B3dVertexKey {
                    pos: [x1, y, 4.0],
                    uv: [1.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
                B3dVertexKey {
                    pos: [x0, y, 4.0],
                    uv: [0.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
            ]
        } else {
            // Facing +Y (toward origin from -Y)
            vec![
                B3dVertexKey {
                    pos: [x1, y, -4.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
                B3dVertexKey {
                    pos: [x0, y, -4.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
                B3dVertexKey {
                    pos: [x0, y, 4.0],
                    uv: [1.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
                B3dVertexKey {
                    pos: [x1, y, 4.0],
                    uv: [0.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, normal_y, 0.0]),
                },
            ]
        };
        let mesh = B3dNode {
            name: format!("{name}_m"),
            raw_kind: 8,
            sphere: [0.0, y, 0.0, 10.0],
            data: B3dNodeData::Mesh {
                mesh_kind: 8,
                mat_idx,
                faces: B3dMeshFaces::Polygons(vec![B3dPolyFace {
                    flags: 1, // lit
                    aux_idx: mat_idx,
                    mat_idx: 32767,
                    tex_sets: 0,
                    intensity: 1.0,
                    vertices: (0..4)
                        .map(|index| B3dFaceVertex {
                            index,
                            uvs: Vec::new(),
                            normal: Some([0.0, normal_y, 0.0]),
                            intensity: None,
                        })
                        .collect(),
                }]),
            },
            slots: Vec::new(),
        };
        B3dNode {
            name: name.into(),
            raw_kind: 7,
            sphere: [0.0, y, 0.0, 10.0],
            data: B3dNodeData::VertexGroup1 {
                hit_ref: String::new(),
                vertex_kind: 2,
                extra_uv_count: 0,
                vertices: verts,
            },
            slots: vec![vec![mesh]],
        }
    };
    let room_b3d = B3dNode {
        name: "room_m".into(),
        raw_kind: 19,
        sphere: [0.0, 0.0, 0.0, 50.0],
        data: B3dNodeData::Room,
        slots: vec![vec![
            add_wall("front_red", 10.0, -1.0, 0, -6.0, 6.0),
            // Rear green wall positioned on +X half only (`x in [1..6]`) so horizontal mirror reflection is testable!
            add_wall("back_green", -10.0, 1.0, 1, 1.0, 6.0),
        ]],
    };
    let b3d = B3dFile {
        header: B3dHeader {
            file_size: 0,
            mat_off_dwords: 0,
            mat_size: 0,
            node_off_dwords: 0,
            node_size: 0,
        },
        materials: vec!["m_red".into(), "m_green".into()],
        groups: Vec::new(),
        nodes: vec![room_b3d],
    };

    let res = openkor_formats::scene_res::SceneResFile {
        mode: openkor_formats::scene_res::SceneResMode::Text,
        colors: Vec::new(),
        effects: Vec::new(),
        sound_files: Vec::new(),
        sounds: Vec::new(),
        mask_files: Vec::new(),
        texture_files: Vec::new(),
        materials: vec![
            openkor_formats::scene_res::MaterialEntry {
                name: "m_red".into(),
                raw_spec: "col 6".into(),
                spec: parse_material_spec("col 6", false), // index 5 = red
            },
            openkor_formats::scene_res::MaterialEntry {
                name: "m_green".into(),
                raw_spec: "col 7".into(),
                spec: parse_material_spec("col 7", false), // index 6 = green
            },
        ],
        palette_files: Vec::new(),
        back_files: Vec::new(),
    };
    let mut g2 = SceneGraph::new();
    let _clu2 = g2.assemble_cluster("mirror_test".to_string(), &b3d, Some(&res), None);
    let root = g2.find_by_name("room_m").expect("room_m");

    let sun_front = SceneLightDesc {
        light_type: SceneLightType::Directional,
        diffuse: [1.0, 1.0, 1.0, 1.0],
        specular: [1.0, 1.0, 1.0, 1.0],
        ambient: [0.2, 0.2, 0.2, 1.0],
        position: Vec3::ZERO,
        direction: Vec3::new(0.0, 1.0, 0.0),
        range: 10_000.0,
        falloff: 1.0,
        attenuation: [1.0, 0.0, 0.0],
        theta: 0.0,
        phi: 0.0,
        fader_priority: 210,
    };
    let sun_back = SceneLightDesc {
        direction: Vec3::new(0.0, -1.0, 0.0),
        ..sun_front
    };

    let render_once =
        |eng: &mut RenderEngine, sub: &mut SceneSubmitter, bank: &mut SceneAssetBank| -> Vec<u8> {
            eng.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.2, 1.0], 1.0, None);
            let cam = VisibilityCamera {
                view_mat: Mat3x4::IDENTITY,
                proj_mat: build_perspective_proj(1.5, 1.125, false, None),
                viewport_width: 160,
                viewport_height: 120,
                near_z: 1.0,
                far_z: 200.0,
                has_d3d_device: true,
                ..VisibilityCamera::default()
            };
            let vis = collect_visible(&g2, root, &cam);
            let compiled = compile_scene_draws_with_lights(
                &g2,
                &vis,
                None,
                &[],
                &[],
                &[sun_front, sun_back],
                &DrawCompileOptions::default(),
                |c| bank.palette_for_cluster(c),
                |c, i| bank.tex_meta(c, i),
                |c, i| bank.mask_dims(c, i),
            );
            sub.submit_compiled_frame(
                eng,
                bank,
                &g2,
                &vis,
                &compiled,
                &FrameRenderParams::full_target(160, 120),
                None,
            )
            .unwrap();

            // Mirror pass at top-center `[40..120, 4..44]`: sees back green wall (`x in [1..6]`)
            // mirrored onto the RIGHT side of the mirror (just like looking in a rear-view mirror:
            // object behind your right shoulder appears on the right side of the mirror!).
            let mirror_rect = ScissorRect {
                x: 40,
                y: 4,
                width: 80,
                height: 40,
            };
            sub.render_mirror_pass(
                eng,
                bank,
                &g2,
                root,
                &Mat3x4::IDENTITY,
                mirror_rect,
                [0.0, 0.0, 0.0, 1.0],
                ScopedFogAmbient {
                    fog_start: 200.0,
                    fog_end: 800.0,
                    fog_palette_idx: -1,
                    ambient: [0.5, 0.5, 0.5],
                },
                None,
                &[],
                &[],
                &[sun_front, sun_back],
                &DrawCompileOptions::default(),
                false,
                true,
                None,
            )
            .unwrap();

            read_rgba(eng)
        };

    let frame1 = render_once(&mut engine, &mut submitter, &mut assets);
    let frame2 = render_once(&mut engine, &mut submitter, &mut assets);
    assert_eq!(frame1, frame2, "repeated renders must be byte-identical");

    // Main scene center (80, 90) sees lit red front wall.
    let main_px = px(&frame1, 160, 80, 90);
    assert!(
        main_px[0] > 180 && main_px[1] < 30,
        "expected red main wall, got {main_px:?}"
    );
    // Mirror right half (100, 24) sees green rear wall (`x in [1..6]` behind right shoulder),
    // while mirror left half (55, 24) sees cleared black sky (NOT main red wall!).
    let mir_right = px(&frame1, 160, 100, 24);
    let mir_left = px(&frame1, 160, 55, 24);
    assert!(
        mir_right[1] > 180 && mir_right[0] < 30,
        "expected green in mirror right, got {mir_right:?}"
    );
    assert_eq!(
        mir_left,
        [0, 0, 0, 255],
        "mirror left must be cleared black, not main wall bleed"
    );
}

#[test]
fn terrain_and_marine_emitters_render_cull_enabled_offscreen() {
    let mut engine = new_engine(160, 120);
    let mut assets = SceneAssetBank::new();
    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("emitters");

    // 1. Synthetic terrain with half below `459.4` (sand) and half above `459.4` (rock).
    let mk_tile = || -> Box<[TerrainCell; TILE_CELLS]> {
        vec![TerrainCell::default(); TILE_CELLS]
            .into_boxed_slice()
            .try_into()
            .unwrap()
    };
    let mut tiles = [mk_tile(), mk_tile(), mk_tile()];
    for tile in &mut tiles {
        for x in 0..257 {
            for y in 0..257 {
                tile[x * 257 + y].height = if x < 128 {
                    TERRAIN_SPLIT_HEIGHT - 12.0
                } else {
                    TERRAIN_SPLIT_HEIGHT + 16.0
                };
            }
        }
    }
    let mut terrain = TerrainRenderer::from_decoded_tiles(tiles, TERRAIN_GRID_BOUNDS);
    let cam_pos = Vec3::new(3550.0, -4500.0, 520.0);
    let view_mat = Mat3x4::translation(-cam_pos).mul_mat(&Mat3x4::rotation_x(0.55));
    let cam = VisibilityCamera {
        view_mat,
        proj_mat: build_perspective_proj(1.5, 1.125, false, None),
        viewport_width: 160,
        viewport_height: 120,
        near_z: 1.0,
        far_z: 2000.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let weather = WeatherVisuals::new(WeatherPreset::Day).apply(&mut g, &mut assets, 0.0);
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let ctx = WorldEmitterCamera {
        camera: &cam,
        camera_world_pos: cam_pos,
        camera_yaw: 0.0,
        fog_scope: weather.fog_scope,
        global_lights: &[weather.directional_light],
        frame_time_secs: 0.0,
        params: FrameRenderParams::full_target(160, 120),
    };
    let tris_bare = terrain
        .render(&mut engine, &mut assets, &g, clu, &ctx, false, None)
        .unwrap();
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let tris = terrain
        .render(&mut engine, &mut assets, &g, clu, &ctx, true, None)
        .unwrap();
    assert!(
        tris_bare > 1000,
        "terrain must emit mesh triangles: {tris_bare}"
    );
    assert!(
        tris > tris_bare,
        "regression (#1): terrain foliage must emit >0 billboard triangles around plateau center (bare={tris_bare}, with_foliage={tris})"
    );
    let rgba_t = read_rgba(&mut engine);
    assert!(
        distinct_color_buckets(&rgba_t) >= 2,
        "terrain render must not be backface-culled blank"
    );

    // 2. Marine sea emitter over retail sea center (`0, 3500, 25`) looking down at waves.
    let mut marine = MarineRenderer::new();
    let sea_pos = Vec3::new(0.0, 3500.0, 25.0);
    let sea_view = Mat3x4::translation(-sea_pos).mul_mat(&Mat3x4::rotation_x(0.45));
    let sea_cam = VisibilityCamera {
        view_mat: sea_view,
        ..cam
    };
    engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
    let sea_ctx = WorldEmitterCamera {
        camera: &sea_cam,
        camera_world_pos: sea_pos,
        camera_yaw: 0.0,
        fog_scope: weather.fog_scope,
        global_lights: &[weather.directional_light],
        frame_time_secs: 1.25,
        params: FrameRenderParams::full_target(160, 120),
    };
    let (sea_tris, _pts) = marine
        .render(&mut engine, &mut assets, &g, clu, Some(clu), &sea_ctx, None)
        .unwrap();
    assert!(sea_tris > 1000);
    let rgba_s = read_rgba(&mut engine);
    let center_sea = px(&rgba_s, 160, 80, 90);
    assert!(
        center_sea[2] > 20,
        "sea surface must render blue water (not backface-culled): {center_sea:?}"
    );
}

#[test]
fn retail_maps_ap_aa_ak_bf_trucks_and_mirror_render_deterministically() {
    let Some(game_dir) = retail_game_dir() else {
        return; // Skip cleanly when retail assets are not mounted.
    };
    let vfs = HostFs::with_root(&game_dir);
    let mut engine = new_engine(320, 240);
    let mut graph = SceneGraph::new();
    let mut assets = SceneAssetBank::new();
    let mut submitter = SceneSubmitter::new();

    // Load COMMON + TRUCKS + Terrain once.
    let common_clu = graph
        .mount_cluster_from_vfs(
            &vfs,
            "common",
            "COMMON/COMMON.B3D",
            Some("COMMON/COMMON.RES"),
            Some("COMMON/COMMON.OVL"),
        )
        .expect("COMMON.B3D");
    assets
        .register_cluster_from_vfs(common_clu, &vfs, "COMMON/COMMON.RES", true)
        .expect("COMMON.RES");
    // Retail `common.plm` entry 255 is olive colorkey `[50, 59, 18]`.
    assert_eq!(assets.base_palette().rgb[255], [50, 59, 18]);

    let trucks_clu = graph
        .mount_cluster_from_vfs(
            &vfs,
            "trucks",
            "COMMON/TRUCKS.B3D",
            Some("COMMON/TRUCKS.RES"),
            Some("COMMON/TRUCKS.OVL"),
        )
        .expect("TRUCKS.B3D");
    assets
        .register_cluster_from_vfs(trucks_clu, &vfs, "COMMON/TRUCKS.RES", false)
        .expect("TRUCKS.RES");
    let vehicles = VehicleVisuals::discover(&graph, trucks_clu);
    assert!(
        vehicles.models.len() >= 20,
        "expected retail TRUCKS.B3D models via *BoothSpace, found {}",
        vehicles.models.len()
    );

    let mut terrain = TerrainRenderer::load_from_vfs(&vfs, "ENV").expect("ENV/terrain0..2.raw");
    let mut marine = MarineRenderer::new();
    let weather = WeatherVisuals::new(WeatherPreset::Day);

    let cases: [(&str, Vec3, f32); 4] = [
        ("ap", Vec3::new(-3020.0, -4625.0, 26.0), 0.4),
        ("aa", Vec3::new(2160.0, -3750.0, 472.0), -0.85),
        ("ak", Vec3::new(-2500.0, -1050.0, 18.0), -0.5),
        ("bf", Vec3::new(100.0, 3500.0, 18.0), 2.4),
    ];

    for (code, pos, yaw) in cases {
        let b3d_path = format!("ENV/{code}.b3d");
        let res_path = format!("ENV/{code}.res");
        let clu = graph
            .mount_cluster_from_vfs(&vfs, code, &b3d_path, Some(&res_path), None)
            .expect(code);
        assets
            .register_cluster_from_vfs(clu, &vfs, &res_path, false)
            .expect(code);

        let best_rooms = find_best_rooms_for_point(&graph, clu, pos, 2);
        assert!(!best_rooms.is_empty(), "{code} must have non-empty rooms");
        let nearest_room = best_rooms[0].0;

        let view_mat = Mat3x4::translation(-pos)
            .mul_mat(&Mat3x4::rotation_z(-yaw))
            .mul_mat(&Mat3x4::rotation_x(0.14));
        let cam = VisibilityCamera {
            view_mat,
            proj_mat: build_perspective_proj(1.5, 1.125, false, Some(320.0 / 240.0)),
            viewport_width: 320,
            viewport_height: 240,
            near_z: 1.0,
            far_z: 2000.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let params = FrameRenderParams::full_target(320, 240);
        let opts = DrawCompileOptions {
            frame_time: 1.0,
            camera_world_pos: pos,
            camera_yaw: yaw,
            ..DrawCompileOptions::default()
        };

        let mut render_map = || -> Vec<u8> {
            let w_out = weather.apply(&mut graph, &mut assets, 1.0);
            engine.clear(
                ClearFlags::COLOR_AND_DEPTH,
                w_out.sky_clear_color,
                1.0,
                None,
            );
            let mut lights = vec![w_out.directional_light];
            let rot = Mat3x4::rotation_z(yaw);
            let fwd = Vec3::new(rot.m[3], rot.m[4], 0.0).normalized();
            let truck_pose = VehicleInstancePose {
                model_idx: 0,
                position: pos + fwd * 18.0 - Vec3::new(0.0, 0.0, 5.0),
                yaw: yaw + 0.5,
                headlights_on: true,
                ..VehicleInstancePose::default()
            };
            lights.extend(vehicles.build_headlights(&truck_pose));

            let emit_ctx = WorldEmitterCamera {
                camera: &cam,
                camera_world_pos: pos,
                camera_yaw: yaw,
                fog_scope: w_out.fog_scope,
                global_lights: &lights,
                frame_time_secs: 1.0,
                params,
            };
            if code == "aa" {
                let tris = terrain
                    .render(
                        &mut engine,
                        &mut assets,
                        &graph,
                        clu,
                        &emit_ctx,
                        true,
                        Some(&vfs),
                    )
                    .unwrap();
                assert!(tris > 1000);
            }
            if code == "bf" {
                marine.reset();
                let (tris, _) = marine
                    .render(
                        &mut engine,
                        &mut assets,
                        &graph,
                        clu,
                        Some(common_clu),
                        &emit_ctx,
                        Some(&vfs),
                    )
                    .unwrap();
                assert!(tris > 1000);
            }

            let mut vis = collect_visible(&graph, nearest_room, &cam);
            if !vis.fog_scopes.is_empty() {
                vis.fog_scopes[0] = w_out.fog_scope;
            }
            let compiled = compile_scene_draws_with_lights(
                &graph,
                &vis,
                None,
                &[],
                &[],
                &lights,
                &opts,
                |c| assets.palette_for_cluster(c),
                |c, idx| assets.tex_meta(c, idx),
                |c, idx| assets.mask_dims(c, idx),
            );
            let stats = submitter
                .submit_compiled_frame(
                    &mut engine,
                    &mut assets,
                    &graph,
                    &vis,
                    &compiled,
                    &params,
                    Some(&vfs),
                )
                .unwrap();
            if stats.batches_submitted == 0 {
                let rname = graph.node(nearest_room).unwrap().name.clone();
                let rsph = graph.compute_child_bounds(nearest_room);
                panic!(
                    "retail map {code} must submit >= 1 draw batch (room={rname} sphere={rsph:?} packets={})",
                    vis.packets.len()
                );
            }

            // Showcase truck on `ap`.
            if code == "ap" {
                // Regression: verify vehicle headlight glares use `TRUCKS.RES`'s `mat_lg_head`
                // (never `COMMON.RES`'s lightning `"flash"`), respect forward-hemisphere visibility,
                // render the ground `effect_Shadow` quad, and restore wheel/cab rest frames!
                let glares =
                    vehicles.build_headlight_glares(&graph, common_clu, &truck_pose, None, 1.0);
                assert_eq!(
                    glares.len(),
                    4,
                    "headlights must synthesize 2 star (kind=0) + 2 vertical beam (kind=1) glares"
                );
                assert_eq!(glares.iter().filter(|g| g.kind == 0).count(), 2);
                assert_eq!(glares.iter().filter(|g| g.kind == 1).count(), 2);
                assert_eq!(
                    glares[0].cluster, trucks_clu,
                    "headlight glares must bind TRUCKS.RES mat_lg_head, not COMMON.RES flash"
                );
                // Camera behind vehicle must NOT emit front headlight glare flares.
                let glares_from_rear = vehicles.build_headlight_glares(
                    &graph,
                    common_clu,
                    &truck_pose,
                    Some(pos),
                    1.0,
                );
                assert!(
                    glares_from_rear.is_empty(),
                    "headlight glares must not show behind the vehicle"
                );
                let rest_before = vehicles.models[0]
                    .wheel_nodes
                    .first()
                    .and_then(|&(wid, _, _)| graph.node_local_matrix(wid));
                let t_stats_no_glare = vehicles
                    .render_instance(
                        &mut submitter,
                        &mut engine,
                        &mut assets,
                        &mut graph,
                        &truck_pose,
                        &cam,
                        &lights,
                        &[],
                        &opts,
                        &params,
                        Some(&vfs),
                    )
                    .unwrap();
                let t_stats = vehicles
                    .render_instance(
                        &mut submitter,
                        &mut engine,
                        &mut assets,
                        &mut graph,
                        &truck_pose,
                        &cam,
                        &lights,
                        &glares,
                        &opts,
                        &params,
                        Some(&vfs),
                    )
                    .unwrap();
                assert!(t_stats.batches_submitted > 0, "truck must submit batches");
                assert!(
                    t_stats.batches_submitted > t_stats_no_glare.batches_submitted,
                    "regression (#3): headlight glares must emit additional draw batches at non-origin world pose"
                );
                let rest_after = vehicles.models[0]
                    .wheel_nodes
                    .first()
                    .and_then(|&(wid, _, _)| graph.node_local_matrix(wid));
                assert_eq!(
                    rest_before, rest_after,
                    "wheel rest frame must stay restored"
                );
                // Regression: `common_SizeLight`, `mat_lg_head`, `mat_lg_stop`, `mat_lg_rvrs`,
                // and `effect_CopGlow*` must classify as EMISSIVE and compile into `PreSsrEmissive`
                // so Pass 6 SSR reflects truck marker lights, headlights, and beacons in puddles.
                let clu_mats = &graph.cluster(trucks_clu).unwrap().materials;
                for mat_name in [
                    "common_SizeLight",
                    "mat_lg_head",
                    "mat_lg_stop",
                    "mat_lg_rvrs",
                    "effect_CopGlowRed",
                    "effect_CopGlowBlue",
                ] {
                    let midx = clu_mats
                        .iter()
                        .position(|m| m.name.eq_ignore_ascii_case(mat_name))
                        .unwrap_or_else(|| panic!("missing {mat_name} in TRUCKS.RES"));
                    let sem = assets.semantic_material(trucks_clu, midx);
                    assert_ne!(
                        sem.flags & openkor_render::SurfaceFlags::EMISSIVE,
                        0,
                        "{mat_name} must carry SurfaceFlags::EMISSIVE for PreSsrEmissive SSR routing"
                    );
                }
                let storm_idx = vehicles
                    .models
                    .iter()
                    .position(|m| m.name.eq_ignore_ascii_case("Storm"))
                    .unwrap_or(0);
                let storm_model = &vehicles.models[storm_idx];
                let storm_mat = Mat3x4::rotation_z(truck_pose.yaw)
                    .mul_mat(&Mat3x4::translation(truck_pose.position));
                let storm_desc = openkor_render::WorldVehicleRenderDesc {
                    body_node: storm_model.root,
                    model_idx: Some(storm_idx),
                    sub_model: 0,
                    visual_world_mat: storm_mat,
                    wheel_nodes: &[],
                    wheel_mats: &[],
                    wheel_count: 0,
                    cab_node: storm_model.cab_node,
                    rock_x: 0.0,
                    rock_y: 0.0,
                    headlights_on: true,
                    brakes_on: true,
                    is_copter: false,
                    draw_shadow: false,
                    shadow_z_local: None,
                    shadow_ground_plane: None,
                    switch_overrides: &[],
                    hidden_overrides: &[],
                    matrix_overrides: &[],
                    shadow_mesh_verts: None,
                };
                let empty_ov = openkor_scene::SceneOverrides::default();
                let compiled_storm = vehicles
                    .compile_world_vehicle_with_overrides(
                        &assets,
                        &graph,
                        &empty_ov,
                        &storm_desc,
                        &cam,
                        &lights,
                        &glares,
                        &opts,
                    )
                    .expect("compile Storm for PreSsrEmissive check");
                let pre_ssr_emissive_stats = submitter
                    .submit_compiled_frame_masked(
                        &mut engine,
                        &mut assets,
                        &graph,
                        &compiled_storm.vis,
                        &compiled_storm.frame,
                        &params,
                        Some(&vfs),
                        openkor_render::SubmitPassMask::PreSsrEmissive,
                    )
                    .unwrap();
                let prepass_stats = submitter
                    .submit_compiled_frame_masked(
                        &mut engine,
                        &mut assets,
                        &graph,
                        &compiled_storm.vis,
                        &compiled_storm.frame,
                        &params,
                        Some(&vfs),
                        openkor_render::SubmitPassMask::PrepassOpaque,
                    )
                    .unwrap();
                let main_opaque_stats = submitter
                    .submit_compiled_frame_masked(
                        &mut engine,
                        &mut assets,
                        &graph,
                        &compiled_storm.vis,
                        &compiled_storm.frame,
                        &params,
                        Some(&vfs),
                        openkor_render::SubmitPassMask::MainOpaque,
                    )
                    .unwrap();
                let blended_zw_stats = submitter
                    .submit_compiled_frame_masked(
                        &mut engine,
                        &mut assets,
                        &graph,
                        &compiled_storm.vis,
                        &compiled_storm.frame,
                        &params,
                        Some(&vfs),
                        openkor_render::SubmitPassMask::BlendedZWriters,
                    )
                    .unwrap();
                let soft_trans_stats = submitter
                    .submit_compiled_frame_masked(
                        &mut engine,
                        &mut assets,
                        &graph,
                        &compiled_storm.vis,
                        &compiled_storm.frame,
                        &params,
                        Some(&vfs),
                        openkor_render::SubmitPassMask::SoftTransparent,
                    )
                    .unwrap();
                let all_stats = submitter
                    .submit_compiled_frame_masked(
                        &mut engine,
                        &mut assets,
                        &graph,
                        &compiled_storm.vis,
                        &compiled_storm.frame,
                        &params,
                        Some(&vfs),
                        openkor_render::SubmitPassMask::All,
                    )
                    .unwrap();
                assert!(
                    pre_ssr_emissive_stats.batches_submitted > 0
                        && prepass_stats.batches_submitted > 0,
                    "Storm with lights on must emit PreSsrEmissive batches (got pre_ssr_emissive={}, main_opaque={}, blended_zw={}, soft_trans={})",
                    pre_ssr_emissive_stats.batches_submitted,
                    main_opaque_stats.batches_submitted,
                    blended_zw_stats.batches_submitted,
                    soft_trans_stats.batches_submitted,
                );
                assert_eq!(
                    main_opaque_stats.accounted_raw_batches()
                        + pre_ssr_emissive_stats.accounted_raw_batches()
                        + blended_zw_stats.accounted_raw_batches()
                        + soft_trans_stats.accounted_raw_batches(),
                    all_stats.accounted_raw_batches(),
                    "SubmitPassMask partition must be disjoint and exhaustive on Storm"
                );
                assert_eq!(
                    main_opaque_stats.triangles_submitted
                        + pre_ssr_emissive_stats.triangles_submitted
                        + blended_zw_stats.triangles_submitted
                        + soft_trans_stats.triangles_submitted,
                    all_stats.triangles_submitted,
                    "SubmitPassMask partition must preserve exact triangle count on Storm"
                );
                // Verify `common_SizeLight` batch specifically lands in `PreSsrEmissive` (not `SoftTransparent` or `BlendedZWriters`).
                let sl_idx = clu_mats
                    .iter()
                    .position(|m| m.name.eq_ignore_ascii_case("common_SizeLight"))
                    .unwrap();
                let has_sl_batch =
                    compiled_storm.frame.batches.iter().any(|b| {
                        b.cluster == trucks_clu && b.material.resolved_material_idx == sl_idx
                    });
                assert!(
                    has_sl_batch,
                    "Storm with headlights_on must emit common_SizeLight marker batches"
                );
                {
                    let mut sl_only = compiled_storm.frame.clone();
                    sl_only.batches.retain(|b| {
                        b.cluster == trucks_clu && b.material.resolved_material_idx == sl_idx
                    });
                    sl_only.sprites_2d.clear();
                    let sl_emissive = submitter
                        .submit_compiled_frame_masked(
                            &mut engine,
                            &mut assets,
                            &graph,
                            &compiled_storm.vis,
                            &sl_only,
                            &params,
                            Some(&vfs),
                            openkor_render::SubmitPassMask::PreSsrEmissive,
                        )
                        .unwrap();
                    let sl_main = submitter
                        .submit_compiled_frame_masked(
                            &mut engine,
                            &mut assets,
                            &graph,
                            &compiled_storm.vis,
                            &sl_only,
                            &params,
                            Some(&vfs),
                            openkor_render::SubmitPassMask::MainOpaque,
                        )
                        .unwrap();
                    assert!(
                        sl_emissive.accounted_raw_batches() + sl_main.accounted_raw_batches()
                            == sl_only.batches.len(),
                        "every common_SizeLight batch must render BEFORE Pass 6 SSR (emissive={}, main={}, total={})",
                        sl_emissive.accounted_raw_batches(),
                        sl_main.accounted_raw_batches(),
                        sl_only.batches.len()
                    );
                }
                // Regression: verify all 59 discovered retail vehicles compute finite exact
                // rendered local AABBs (including `Instance` wheels on BMW/DAF/Kamaz) with
                // valid ground clearance so none float, sink, or drop their shadow below road.
                for m in &vehicles.models {
                    let span_z = m.bounds_max.z - m.bounds_min.z;
                    assert!(
                        m.bounds_min.z.is_finite()
                            && m.bounds_max.z.is_finite()
                            && span_z > 0.5
                            && span_z < 12.0,
                        "vehicle '{}' has invalid local Z bounds: min={} max={}",
                        m.name,
                        m.bounds_min.z,
                        m.bounds_max.z
                    );
                }
                if let Some(kamaz_idx) = vehicles
                    .models
                    .iter()
                    .position(|m| m.name.eq_ignore_ascii_case("Kamaz"))
                {
                    let clearance = vehicles.ground_clearance(kamaz_idx);
                    assert!(
                        clearance > 0.25 && clearance < 2.5,
                        "Kamaz ground clearance out of range: {clearance}"
                    );
                    let kamaz_pose = VehicleInstancePose {
                        model_idx: kamaz_idx,
                        ..truck_pose
                    };
                    let k_stats = vehicles
                        .render_instance(
                            &mut submitter,
                            &mut engine,
                            &mut assets,
                            &mut graph,
                            &kamaz_pose,
                            &cam,
                            &lights,
                            &[],
                            &opts,
                            &params,
                            Some(&vfs),
                        )
                        .unwrap();
                    assert!(
                        k_stats.accounted_raw_batches() >= 10,
                        "Kamaz must submit chassis + wheels + shadow batches (raw={}, draws={})",
                        k_stats.accounted_raw_batches(),
                        k_stats.batches_submitted
                    );
                }

                // Rear-view mirror pass on `ap`.
                submitter
                    .render_mirror_pass(
                        &mut engine,
                        &mut assets,
                        &graph,
                        nearest_room,
                        &view_mat,
                        ScissorRect {
                            x: 100,
                            y: 8,
                            width: 120,
                            height: 48,
                        },
                        w_out.sky_clear_color,
                        w_out.fog_scope,
                        None,
                        &[],
                        &[],
                        &lights,
                        &opts,
                        false,
                        false,
                        Some(&vfs),
                    )
                    .unwrap();
            }

            read_rgba(&mut engine)
        };

        let a = render_map();
        let b = render_map();
        assert!(
            a == b,
            "retail map {code} offscreen render must be byte-identical (diff_bytes={})",
            a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
        );
        let colors = distinct_color_buckets(&a);
        assert!(
            colors >= 16,
            "retail map {code} expected rich multi-color render (>=16 buckets), got {colors}"
        );

        assets.unload_cluster(&mut engine, clu);
        graph.unmount_cluster(clu);
    }

    assets.unload_all(&mut engine);
}
