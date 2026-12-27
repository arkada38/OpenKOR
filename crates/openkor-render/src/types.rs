//! Public data types, enums, and configuration for `openkor-render`.

use core::fmt;

/// Maximum simultaneous hardware lights in the D3D7 WGSL vertex shader.
pub const MAX_SHADER_LIGHTS: usize = 8;

/// Maximum texture blend stages supported by the D3D7 WGSL combiner.
pub const MAX_TEXTURE_STAGES: usize = 2;

/// Generational texture handle (`0` is reserved as invalid/unbound).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TextureId(pub u64);

impl TextureId {
    /// Sentinel representing an unbound / invalid texture handle.
    pub const INVALID: Self = Self(0);

    /// Packs a 1-based slot index and generation into a non-zero `TextureId`.
    #[inline]
    pub const fn from_parts(slot: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | (slot as u64))
    }

    /// Returns the 0-based slot index and generation if valid.
    #[inline]
    pub const fn parts(self) -> Option<(usize, u32)> {
        if self.0 == 0 {
            return None;
        }
        let slot = (self.0 & 0xFFFF_FFFF) as u32;
        let generation = (self.0 >> 32) as u32;
        if slot == 0 {
            None
        } else {
            Some(((slot - 1) as usize, generation))
        }
    }

    /// Returns `true` if this handle is non-zero.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Generational static vertex/index slab buffer handle (`0` is reserved as invalid/unbound).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct StaticBufferId(pub u64);

impl StaticBufferId {
    /// Sentinel representing an unbound / invalid static buffer handle.
    pub const INVALID: Self = Self(0);

    /// Packs a 1-based slot index and generation into a non-zero `StaticBufferId`.
    #[inline]
    pub const fn from_parts(slot: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | (slot as u64))
    }

    /// Returns the 0-based slot index and generation if valid.
    #[inline]
    pub const fn parts(self) -> Option<(usize, u32)> {
        if self.0 == 0 {
            return None;
        }
        let slot = (self.0 & 0xFFFF_FFFF) as u32;
        let generation = (self.0 >> 32) as u32;
        if slot == 0 {
            None
        } else {
            Some(((slot - 1) as usize, generation))
        }
    }

    /// Returns `true` if this handle is non-zero.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
}

/// Bitmask constants for [`AdapterInfo::supported_msaa_mask`].
pub const MSAA_MASK_1X: u8 = 1 << 0;
pub const MSAA_MASK_2X: u8 = 1 << 1;
pub const MSAA_MASK_4X: u8 = 1 << 2;

/// Left/Right 3D offscreen side-mirror RTT target slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SideMirrorSlot {
    Left = 0,
    Right = 1,
}

impl SideMirrorSlot {
    /// Returns the `0`/`1` array index for this mirror slot.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Per-flush TBDR pass-store and transient attachment telemetry reported by
/// [`crate::RenderEngine::last_flush_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassStoreStats {
    /// Total scene render passes encoded during the flush.
    pub scene_passes: u32,
    /// Number of scene passes that discarded `scene_color_msaa` (`StoreOp::Discard` with resolve).
    pub msaa_color_discards: u32,
    /// Number of scene passes that discarded `scene_depth` (`StoreOp::Discard`).
    pub depth_discards: u32,
    /// Number of leading full-frame depth-only `ClearSubRect` ops promoted to hardware `LoadOp::Clear`.
    pub promoted_depth_clears: u32,
    /// Number of automatic `scene_color -> scene_color_msaa` seed blits issued before `LoadOp::Load`.
    pub msaa_seed_blits: u32,
    /// Number of Pass 6b SSR Composite / Pass 8 Cab Composite draws fused into a following
    /// `PostSsr1x` render pass (eliminating separate full-res `scene_hdr` `Load+Store` passes).
    pub fused_composite_passes: u32,
    /// Total GPU 3D and shadow draw calls encoded during the flush.
    pub draw_calls_3d: u32,
    /// Subset of `draw_calls_3d` emitted with hardware `instance_count > 1`.
    pub instanced_draw_calls_3d: u32,
    /// Total 3D and shadow instances drawn (`sum(instance_count)` across `draw_calls_3d`).
    pub instances_drawn_3d: u32,
    /// Main HDR/LDR color clears issued during the flush (excluding `ResolveHdrToLdr`'s
    /// fullscreen-overwrite `LoadOp::Clear`).
    pub color_clears: u32,
}

impl PassStoreStats {
    /// Accumulates another flush's counters into this per-frame total.
    #[inline]
    pub fn accumulate(&mut self, other: Self) {
        self.scene_passes = self.scene_passes.saturating_add(other.scene_passes);
        self.msaa_color_discards = self
            .msaa_color_discards
            .saturating_add(other.msaa_color_discards);
        self.depth_discards = self.depth_discards.saturating_add(other.depth_discards);
        self.promoted_depth_clears = self
            .promoted_depth_clears
            .saturating_add(other.promoted_depth_clears);
        self.msaa_seed_blits = self.msaa_seed_blits.saturating_add(other.msaa_seed_blits);
        self.fused_composite_passes = self
            .fused_composite_passes
            .saturating_add(other.fused_composite_passes);
        self.draw_calls_3d = self.draw_calls_3d.saturating_add(other.draw_calls_3d);
        self.instanced_draw_calls_3d = self
            .instanced_draw_calls_3d
            .saturating_add(other.instanced_draw_calls_3d);
        self.instances_drawn_3d = self
            .instances_drawn_3d
            .saturating_add(other.instances_drawn_3d);
        self.color_clears = self.color_clears.saturating_add(other.color_clears);
    }
}

/// Transient developer A/B pass-bypass switches applied inside `RenderEngine` without
/// freeing or reallocating user render targets or modifying persisted configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DevRenderPassBypass {
    pub disable_gtao: bool,
    pub disable_ssr: bool,
    pub disable_bloom: bool,
    pub disable_fxaa: bool,
    /// Suppresses EnvProbe cubemap fallback on reflective surfaces so SSR misses render black.
    pub ssr_only: bool,
}

/// Per-frame GPU resource, pass-store, and target VRAM telemetry reported by
/// [`crate::RenderEngine::last_frame_resource_stats`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderResourceStats {
    /// Accumulated TBDR pass-store and draw/instance counts across all flushes of the last frame.
    pub frame_pass_stats: PassStoreStats,
    /// Number of non-empty GPU flushes executed in the last completed frame.
    pub flush_count: u32,
    /// Live GPU-resident textures currently allocated in `RenderEngine`.
    pub active_textures: u32,
    /// Live GPU-resident static mesh slab buffers currently allocated in `RenderEngine`.
    pub active_static_buffers: u32,
    /// Cached 3D scene `RenderPipeline` variants.
    pub cached_scene_pipelines: u32,
    /// Dynamic scene vertex bytes uploaded via staging during the last completed frame.
    pub staged_vertex_bytes_frame: u64,
    /// Estimated total VRAM consumed by active render targets (bytes).
    pub estimated_target_vram_bytes: u64,
    /// Active GPU adapter name.
    pub adapter_name: String,
    /// Active `wgpu` backend name (e.g. `"Metal"`, `"Vulkan"`, `"Dx12"`).
    pub backend_name: String,
    /// Current 3D HDR render resolution `(width, height)`.
    pub hdr_dims: (u32, u32),
    /// Current native 2D scene resolution `(width, height)`.
    pub scene_dims: (u32, u32),
    /// Effective MSAA sample count (`1`, `2`, or `4`).
    pub msaa_samples: u32,
}

/// Per-instance world transform and sRGB RGBA tint for hardware GPU instancing
/// (`draw_3d_static_instanced` / `draw_3d_instanced`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceTransform {
    /// Column-major 4×4 model-to-world matrix.
    pub world_matrix: [f32; 16],
    /// Per-instance sRGB RGBA tint (`[1, 1, 1, 1]` by default).
    pub tint_rgba: [f32; 4],
}

impl InstanceTransform {
    /// Creates an [`InstanceTransform`] with the given world matrix and neutral `[1, 1, 1, 1]` tint.
    #[inline]
    #[must_use]
    pub const fn from_world(world_matrix: [f32; 16]) -> Self {
        Self {
            world_matrix,
            tint_rgba: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Minimum supported 3D internal render scale factor (`50%`).
pub const RENDER_SCALE_MIN: f32 = 0.50;
/// Maximum supported 3D internal render scale factor (`150%`).
pub const RENDER_SCALE_MAX: f32 = 1.50;

/// Clamps a requested 3D render scale factor to [`RENDER_SCALE_MIN`]..=[`RENDER_SCALE_MAX`],
/// falling back to `1.0` for non-finite inputs (`NaN` / `±inf`).
#[inline]
#[must_use]
pub fn sanitize_render_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(RENDER_SCALE_MIN, RENDER_SCALE_MAX)
    } else {
        1.0
    }
}

/// Resolves the automatic HiDPI 3D internal render scale from native drawable dimensions
/// (`<= 1920 px` long edge -> `1.00`, `1921..=2560 px` -> `0.85`, `> 2560 px` -> `0.67`).
///
/// 2D HUD, menus, fonts, and map overlays always remain at native `scene_size()`.
/// Deviation DEV-041.
#[inline]
#[must_use]
pub const fn resolve_auto_render_scale(scene_w: u32, scene_h: u32) -> f32 {
    let long_edge = if scene_w >= scene_h { scene_w } else { scene_h };
    if long_edge <= 1920 {
        1.00
    } else if long_edge <= 2560 {
        0.85
    } else {
        0.67
    }
}

/// Dynamic environment cubemap, procedural puddles, and wet-road specular quality (`DEV-037`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ReflectionQuality {
    #[default]
    Off = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Ultra = 4,
}

impl ReflectionQuality {
    /// Returns `true` when dynamic cubemap & wet-road reflections are active.
    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Square per-face `Rgba16Float` cubemap resolution in texels (`0` when `Off`).
    #[inline]
    #[must_use]
    pub const fn cubemap_resolution(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low | Self::Medium => 64,
            Self::High | Self::Ultra => 128,
        }
    }

    /// Number of mip levels for the active cubemap (`0` when `Off`).
    #[inline]
    #[must_use]
    pub const fn mip_count(self) -> u32 {
        let res = self.cubemap_resolution();
        if res == 0 { 0 } else { res.ilog2() + 1 }
    }

    /// Desktop Screen-Space Reflection resolution divisor relative to HDR size
    /// (`High -> Some(2)` Half-Res, `Ultra -> Some(1)` Full-Res, `< High -> None`).
    #[inline]
    #[must_use]
    pub const fn ssr_scale_divisor(self) -> Option<u32> {
        match self {
            Self::High => Some(2),
            Self::Ultra => Some(1),
            Self::Off | Self::Low | Self::Medium => None,
        }
    }

    /// Packed `reflection_flags` byte stored in `FrameUniforms::frame_flags.w` bits `16..24`:
    /// - bit 0 (`1`): dynamic cubemap IBL enabled
    /// - bit 1 (`2`): procedural world-space road puddles enabled (`Medium`+)
    /// - bit 2 (`4`): animated raindrop puddle ripples enabled (`Medium`+)
    /// - bit 3 (`8`): analytic GGX light specular enabled (`Low`+)
    /// - bit 4 (`16`): `SSR_ACTIVE` (set dynamically by `RenderEngine` during Pass 5 when Prepass ran)
    #[inline]
    #[must_use]
    pub const fn shader_flags(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low => 0b0000_1001,
            Self::Medium | Self::High | Self::Ultra => 0b0000_1111,
        }
    }
}

/// Dynamic sun/moon Cascaded Shadow Map quality preset (`openkor.ini` `[GRAPHICS] shadows`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShadowQuality {
    #[default]
    Off = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Ultra = 4,
}

impl ShadowQuality {
    /// Number of CSM cascades (`0` when `Off`, `2..=4` when active).
    #[inline]
    #[must_use]
    pub const fn cascade_count(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low => 2,
            Self::Medium | Self::High => 3,
            Self::Ultra => 4,
        }
    }

    /// Per-cascade square depth map resolution in texels (`0` when `Off`).
    #[inline]
    #[must_use]
    pub const fn resolution(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Low | Self::Medium => 1024,
            Self::High | Self::Ultra => 2048,
        }
    }

    /// Maximum world-space shadow reach in meters (`0.0` when `Off`).
    #[inline]
    #[must_use]
    pub const fn max_distance(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::Low => 120.0,
            Self::Medium => 200.0,
            Self::High => 260.0,
            Self::Ultra => 360.0,
        }
    }

    /// WGSL shadow filter mode (`0` = 4-tap PCF, `1` = 9-tap IGN Poisson, `2` = 12-tap IGN Poisson).
    #[inline]
    #[must_use]
    pub const fn filter_mode(self) -> u32 {
        match self {
            Self::Off | Self::Low | Self::Medium => 0,
            Self::High => 1,
            Self::Ultra => 2,
        }
    }

    /// Whether the farthest cascade updates on alternating frames (caching its last `view_proj`).
    #[inline]
    #[must_use]
    pub const fn stagger_last_cascade(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Returns `true` when dynamic CSM shadows are enabled.
    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Configuration for creating a [`crate::RenderEngine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderConfig {
    /// Initial native target width in pixels (clamped to `>= 1`).
    pub width: u32,
    /// Initial native target height in pixels (clamped to `>= 1`).
    pub height: u32,
    /// If `true`, skip hardware adapters and request a software fallback adapter.
    pub force_fallback_adapter: bool,
    /// If `true`, prefer `PresentMode::AutoVsync`; otherwise `AutoNoVsync`.
    pub vsync: bool,
    /// Requested multisample anti-aliasing count (`1`, `2`, or `4`; clamped to highest supported).
    pub msaa_samples: u32,
    /// Decoupled 3D internal render scale (`0.50..=1.50`, default `1.0`).
    pub render_scale: f32,
    /// When `true`, automatically resolves internal 3D HDR scale from drawable dimensions via
    /// [`resolve_auto_render_scale`] on creation and `resize()` (default `false`).
    pub auto_render_scale: bool,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width: 800,
            height: 600,
            force_fallback_adapter: false,
            vsync: true,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
        }
    }
}

/// Information about the active GPU adapter selected by `wgpu`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterInfo {
    pub name: String,
    pub backend: String,
    pub is_software: bool,
    pub max_texture_dimension_2d: u32,
    pub max_buffer_size: u64,
    pub supports_wireframe: bool,
    /// `true` when the adapter supports `wgpu::Features::TIMESTAMP_QUERY` for GPU pass timings.
    pub supports_timestamp_query: bool,
    /// `true` when the adapter supports `wgpu::Features::DEPTH_CLIP_CONTROL` for hardware shadow depth clamping.
    pub supports_depth_clip_control: bool,
    /// Bitmask of supported scene MSAA sample counts (`MSAA_MASK_1X | MSAA_MASK_2X | MSAA_MASK_4X`).
    pub supported_msaa_mask: u8,
}

impl AdapterInfo {
    /// Returns `true` if `samples` (`1`, `2`, or `4`) is supported for scene color + depth + resolve.
    #[inline]
    pub const fn supports_msaa(&self, samples: u32) -> bool {
        let bit = match samples {
            1 => MSAA_MASK_1X,
            2 => MSAA_MASK_2X,
            4 => MSAA_MASK_4X,
            _ => return false,
        };
        (self.supported_msaa_mask & bit) != 0
    }

    /// Resolves `requested` MSAA sample count to the highest supported count `<= requested.clamp(1, 4)`.
    #[inline]
    pub const fn resolve_msaa_samples(&self, requested: u32) -> u32 {
        let clamped = if requested <= 1 {
            1
        } else if requested >= 4 {
            4
        } else {
            requested
        };
        if clamped >= 4 && self.supports_msaa(4) {
            4
        } else if clamped >= 2 && self.supports_msaa(2) {
            2
        } else {
            1
        }
    }
}

/// Typed errors returned by renderer creation, upload, readback, and presentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    /// No compatible `wgpu` adapter (hardware or software fallback) was found.
    NoAdapter,
    /// Creating the `wgpu` surface from the supplied window target failed.
    SurfaceCreation(String),
    /// The surface reported zero supported texture formats.
    UnsupportedSurface,
    /// Requesting the logical GPU device failed.
    DeviceRequest(String),
    /// Surface frame acquisition failed.
    SurfaceAcquire(String),
    /// Invalid input dimensions, pitch, buffer length, or arguments.
    InvalidInput(String),
    /// Requested resource (such as `GrabbedScene` or `TextureId`) is not available.
    ResourceUnavailable(String),
    /// Mapping a GPU readback staging buffer failed.
    ReadbackFailed(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no compatible wgpu adapter found"),
            Self::SurfaceCreation(msg) => write!(f, "surface creation failed: {msg}"),
            Self::UnsupportedSurface => write!(f, "surface exposes no compatible texture formats"),
            Self::DeviceRequest(msg) => write!(f, "wgpu device request failed: {msg}"),
            Self::SurfaceAcquire(msg) => write!(f, "surface acquire failed: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid render input: {msg}"),
            Self::ResourceUnavailable(msg) => write!(f, "render resource unavailable: {msg}"),
            Self::ReadbackFailed(msg) => write!(f, "GPU readback failed: {msg}"),
        }
    }
}

impl std::error::Error for RenderError {}

/// Retail DirectDraw / Direct3D 7 source pixel formats supported for upload and 2D presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Rgb565,
    Rgb555,
    Argb4444,
    Argb1555,
    V8U8,
    Index8,
    /// 32-bit `0xXXRRGGBB` opaque format (`pfAMask == 0`): forces `alpha = 0xFF`.
    Xrgb8888,
    /// 32-bit `0xAARRGGBB` alpha format (`pfAMask != 0`): preserves source alpha.
    Argb8888,
    /// 32-bit packed `R, G, B, A` bytes (in-memory RGBA8).
    Rgba8,
}

impl PixelFormat {
    /// Returns bytes per pixel for this format.
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Index8 => 1,
            Self::Rgb565 | Self::Rgb555 | Self::Argb4444 | Self::Argb1555 | Self::V8U8 => 2,
            Self::Xrgb8888 | Self::Argb8888 | Self::Rgba8 => 4,
        }
    }

    /// Returns `true` if this format carries per-pixel alpha that should trigger edge dilation.
    #[inline]
    pub const fn has_alpha_channel(self) -> bool {
        matches!(self, Self::Argb4444 | Self::Argb1555 | Self::Argb8888)
    }
}

/// Source surface for GPU readback operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadbackSource {
    /// Active offscreen native scene color target (`scene_color`).
    Scene,
    /// Native-resolution scene snapshot captured via `snapshot_scene`.
    GrabbedScene,
}

/// Output pixel format for readback packing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadbackFormat {
    /// 16-bit RGB565 little-endian (`2` bytes/pixel).
    Rgb565,
    /// 32-bit `0xFFRRGGBB` little-endian (`4` bytes/pixel).
    Xrgb8888,
    /// 32-bit packed `R, G, B, A` bytes (`4` bytes/pixel).
    Rgba8,
}

impl ReadbackFormat {
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb565 => 2,
            Self::Xrgb8888 | Self::Rgba8 => 4,
        }
    }
}

/// Direct3D 7 primitive topologies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum PrimitiveType {
    PointList = 1,
    LineList = 2,
    LineStrip = 3,
    TriangleList = 4,
    TriangleStrip = 5,
    TriangleFan = 6,
}

impl PrimitiveType {
    pub const fn from_d3d(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::PointList),
            2 => Some(Self::LineList),
            3 => Some(Self::LineStrip),
            4 => Some(Self::TriangleList),
            5 => Some(Self::TriangleStrip),
            6 => Some(Self::TriangleFan),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_triangle(self) -> bool {
        matches!(
            self,
            Self::TriangleList | Self::TriangleStrip | Self::TriangleFan
        )
    }

    #[inline]
    pub const fn min_vertices(self) -> usize {
        match self {
            Self::PointList => 1,
            Self::LineList | Self::LineStrip => 2,
            Self::TriangleList | Self::TriangleStrip | Self::TriangleFan => 3,
        }
    }
}

/// Direct3D 7 depth/alpha comparison function (`D3DCMP_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum CompareFunc {
    Never = 1,
    Less = 2,
    Equal = 3,
    LessEqual = 4,
    Greater = 5,
    NotEqual = 6,
    GreaterEqual = 7,
    Always = 8,
}

impl CompareFunc {
    pub const fn from_d3d(raw: u32) -> Self {
        match raw {
            1 => Self::Never,
            2 => Self::Less,
            3 => Self::Equal,
            4 => Self::LessEqual,
            5 => Self::Greater,
            6 => Self::NotEqual,
            7 => Self::GreaterEqual,
            _ => Self::Always,
        }
    }
}

/// Direct3D 7 alpha blend factor (`D3DBLEND_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum BlendFactor {
    Zero = 1,
    One = 2,
    SrcColor = 3,
    InvSrcColor = 4,
    SrcAlpha = 5,
    InvSrcAlpha = 6,
    DstAlpha = 7,
    InvDstAlpha = 8,
    DstColor = 9,
    InvDstColor = 10,
    SrcAlphaSat = 11,
    BothSrcAlpha = 12,
    BothInvSrcAlpha = 13,
}

impl BlendFactor {
    pub const fn from_d3d(raw: u32) -> Self {
        match raw {
            1 => Self::Zero,
            2 => Self::One,
            3 => Self::SrcColor,
            4 => Self::InvSrcColor,
            5 => Self::SrcAlpha,
            6 => Self::InvSrcAlpha,
            7 => Self::DstAlpha,
            8 => Self::InvDstAlpha,
            9 => Self::DstColor,
            10 => Self::InvDstColor,
            11 => Self::SrcAlphaSat,
            12 => Self::BothSrcAlpha,
            13 => Self::BothInvSrcAlpha,
            _ => Self::One,
        }
    }
}

/// Direct3D 7 face culling mode (`D3DCULL_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum CullMode {
    None = 1,
    Cw = 2,
    Ccw = 3,
}

impl CullMode {
    pub const fn from_d3d(raw: u32) -> Self {
        match raw {
            2 => Self::Cw,
            3 => Self::Ccw,
            _ => Self::None,
        }
    }
}

/// Direct3D 7 polygon fill mode (`D3DFILL_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum FillMode {
    Point = 1,
    Wireframe = 2,
    Solid = 3,
}

impl FillMode {
    pub const fn from_d3d(raw: u32) -> Self {
        match raw {
            1 => Self::Point,
            2 => Self::Wireframe,
            _ => Self::Solid,
        }
    }
}

/// Direct3D 7 texture addressing mode (`D3DTADDRESS_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum TexAddress {
    Wrap = 1,
    Mirror = 2,
    Clamp = 3,
}

impl TexAddress {
    pub const fn from_d3d(raw: u32) -> Self {
        match raw {
            2 => Self::Mirror,
            3 | 4 => Self::Clamp,
            _ => Self::Wrap,
        }
    }
}

/// Texture filter mode for magnification, minification, and mipmapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FilterMode {
    Nearest,
    Linear,
}

impl FilterMode {
    #[inline]
    pub const fn from_d3d_filter(raw: u32) -> Self {
        if raw == 1 {
            Self::Nearest
        } else {
            Self::Linear
        }
    }
}

/// Direct3D 7 light kind (`D3DLIGHT_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum LightType {
    Point = 1,
    Spot = 2,
    Directional = 3,
}

impl LightType {
    pub const fn from_d3d(raw: u32) -> Self {
        match raw {
            1 => Self::Point,
            2 => Self::Spot,
            _ => Self::Directional,
        }
    }
}

/// Clear target flags matching D3D7 `D3DCLEAR_TARGET` (1) and `D3DCLEAR_ZBUFFER` (2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ClearFlags {
    pub color: bool,
    pub depth: bool,
}

impl ClearFlags {
    pub const COLOR: Self = Self {
        color: true,
        depth: false,
    };
    pub const DEPTH: Self = Self {
        color: false,
        depth: true,
    };
    pub const COLOR_AND_DEPTH: Self = Self {
        color: true,
        depth: true,
    };

    #[inline]
    pub const fn is_empty(self) -> bool {
        !self.color && !self.depth
    }
}

/// Top-down unsigned pixel rectangle used for scissor and crop bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ScissorRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Native top-down pixel viewport (signed `x`/`y` allowed for overhanging mirrors).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelViewport {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl PixelViewport {
    #[inline]
    pub const fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width: width as i32,
            height: height as i32,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }
}

/// Logical game viewport (`x, y, width, height`) used for `XYZRHW` screen projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogicalViewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl LogicalViewport {
    #[inline]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Scoped 2D/HUD widescreen scaling transform around an anchor point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudTransform {
    pub active: bool,
    pub apply_to_viewport: bool,
    pub src_anchor_x: f32,
    pub src_anchor_y: f32,
    pub dst_anchor_x: f32,
    pub dst_anchor_y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
}

impl Default for HudTransform {
    fn default() -> Self {
        Self {
            active: false,
            apply_to_viewport: false,
            src_anchor_x: 0.0,
            src_anchor_y: 0.0,
            dst_anchor_x: 0.0,
            dst_anchor_y: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
        }
    }
}

/// Compact 3D scene vertex (`36` bytes on GPU: `Float32x3` pos, `Snorm8x4` normal,
/// `Unorm8x4` sRGB diffuse RGBA, `Float32x2` uv0, `Float32x2` uv1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// sRGB `[r, g, b, a]` bytes (`0..=255`), decoded to linear RGB in `scene_3d.wgsl`.
    pub color: [u8; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
}

impl Default for Vertex3D {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            color: [255, 255, 255, 255],
            uv0: [0.0, 0.0],
            uv1: [0.0, 0.0],
        }
    }
}

impl Vertex3D {
    #[inline]
    #[must_use]
    pub const fn new(
        pos: [f32; 3],
        normal: [f32; 3],
        color: [u8; 4],
        uv0: [f32; 2],
        uv1: [f32; 2],
    ) -> Self {
        Self {
            pos,
            normal,
            color,
            uv0,
            uv1,
        }
    }

    /// Constructs a [`Vertex3D`] from a D3D7 `0xAARRGGBB` diffuse color.
    #[inline]
    #[must_use]
    pub const fn from_d3d_argb(
        pos: [f32; 3],
        normal: [f32; 3],
        argb: u32,
        uv0: [f32; 2],
        uv1: [f32; 2],
    ) -> Self {
        Self {
            pos,
            normal,
            color: [
                ((argb >> 16) & 0xFF) as u8,
                ((argb >> 8) & 0xFF) as u8,
                (argb & 0xFF) as u8,
                ((argb >> 24) & 0xFF) as u8,
            ],
            uv0,
            uv1,
        }
    }

    /// Constructs a [`Vertex3D`] from normalized sRGB `[r, g, b, a]` floats (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn from_f32_color(
        pos: [f32; 3],
        normal: [f32; 3],
        color: [f32; 4],
        uv0: [f32; 2],
        uv1: [f32; 2],
    ) -> Self {
        Self {
            pos,
            normal,
            color: quantize_rgba_u8(color),
            uv0,
            uv1,
        }
    }
}

/// Compact 2D UI / HUD / sprite quad vertex (`28` bytes on GPU: `Float32x2` pos,
/// `Float32x2` uv, `Unorm8x4` sRGB RGBA, `Unorm16x4` sub-texel `uv_clamp`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex2D {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    /// sRGB `[r, g, b, a]` bytes (`0..=255`).
    pub color: [u8; 4],
    /// Normalized `[u_min, v_min, u_max, v_max]` clamp box for `sharp_2d` anti-bleed.
    pub uv_clamp: [f32; 4],
}

impl Default for Vertex2D {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0],
            uv: [0.0, 0.0],
            color: [255, 255, 255, 255],
            uv_clamp: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

impl Vertex2D {
    #[inline]
    #[must_use]
    pub const fn new(pos: [f32; 2], uv: [f32; 2], color: [u8; 4], uv_clamp: [f32; 4]) -> Self {
        Self {
            pos,
            uv,
            color,
            uv_clamp,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_f32_color(
        pos: [f32; 2],
        uv: [f32; 2],
        color: [f32; 4],
        uv_clamp: [f32; 4],
    ) -> Self {
        Self {
            pos,
            uv,
            color: quantize_rgba_u8(color),
            uv_clamp,
        }
    }
}

#[inline]
pub(crate) fn quantize_rgba_u8(c: [f32; 4]) -> [u8; 4] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
    ]
}

/// 2D `dev_menu` overlay vertex matching `DmVertex` (`20` bytes: `x, y, u, v, rgba8`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayVertex {
    pub x: f32,
    pub y: f32,
    pub u: f32,
    pub v: f32,
    /// Little-endian ABGR packed RGBA8 (`R` in bits `0..8`, `A` in bits `24..32`).
    pub rgba: u32,
}

/// Active D3D7 fixed-function / Phase 3 clustered light description.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightDesc {
    pub kind: LightType,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub diffuse: [f32; 4],
    pub ambient: [f32; 4],
    pub attenuation: [f32; 3],
    pub range: f32,
    pub falloff: f32,
    pub theta: f32,
    pub phi: f32,
    /// Grazing-angle `N·L` lift (`0.0` = standard Lambert; `> 0.0` = `BeamShape` headlight/siren lift).
    pub grazing_lift: f32,
    /// Assigned spotlight shadow atlas slot (`-1` = unshadowed, `0..16` = active atlas slot).
    pub shadow_slot: i32,
    /// Smooth spotlight shadow strength (`0.0..=1.0`, ignored when `shadow_slot < 0`).
    pub shadow_strength: f32,
}

impl Default for LightDesc {
    fn default() -> Self {
        Self {
            kind: LightType::Directional,
            position: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [0.0, 0.0, 0.0, 1.0],
            attenuation: [1.0, 0.0, 0.0],
            range: 0.0,
            falloff: 1.0,
            theta: 0.0,
            phi: 0.0,
            grazing_lift: 0.0,
            shadow_slot: -1,
            shadow_strength: 0.0,
        }
    }
}

/// Transient in-shader diagnostic visualization mode controlled from `F11` `dev_menu` Tab 5.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RenderDebugView {
    #[default]
    Off = 0,
    LightClusterHeatmap = 1,
    LinearDepth = 2,
    ShadowCascades = 3,
    ShadowAtlas = 4,
    PuddleMask = 5,
    Roughness = 6,
    Normals = 7,
    SSRConfidence = 8,
    AmbientOcclusion = 9,
    Overexposure = 10,
}

impl RenderDebugView {
    /// All active (non-`Off`) debug views in canonical ascending discriminant order.
    pub const ALL_ACTIVE: [Self; 10] = [
        Self::LightClusterHeatmap,
        Self::LinearDepth,
        Self::ShadowCascades,
        Self::ShadowAtlas,
        Self::PuddleMask,
        Self::Roughness,
        Self::Normals,
        Self::SSRConfidence,
        Self::AmbientOcclusion,
        Self::Overexposure,
    ];

    /// Bitmask value (`1 << (self as u32)`) for active views, or `0` for `Off`.
    #[inline]
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::Off => 0,
            other => 1u32 << (other as u32),
        }
    }

    /// Converts a raw discriminant (`0..=10`) back into [`RenderDebugView`].
    #[inline]
    #[must_use]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Off),
            1 => Some(Self::LightClusterHeatmap),
            2 => Some(Self::LinearDepth),
            3 => Some(Self::ShadowCascades),
            4 => Some(Self::ShadowAtlas),
            5 => Some(Self::PuddleMask),
            6 => Some(Self::Roughness),
            7 => Some(Self::Normals),
            8 => Some(Self::SSRConfidence),
            9 => Some(Self::AmbientOcclusion),
            10 => Some(Self::Overexposure),
            _ => None,
        }
    }

    /// Cycles `Off -> LightClusterHeatmap -> LinearDepth -> ShadowCascades -> ShadowAtlas -> PuddleMask -> Roughness -> Normals -> SSRConfidence -> AmbientOcclusion -> Overexposure -> Off`.
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Off => Self::LightClusterHeatmap,
            Self::LightClusterHeatmap => Self::LinearDepth,
            Self::LinearDepth => Self::ShadowCascades,
            Self::ShadowCascades => Self::ShadowAtlas,
            Self::ShadowAtlas => Self::PuddleMask,
            Self::PuddleMask => Self::Roughness,
            Self::Roughness => Self::Normals,
            Self::Normals => Self::SSRConfidence,
            Self::SSRConfidence => Self::AmbientOcclusion,
            Self::AmbientOcclusion => Self::Overexposure,
            Self::Overexposure => Self::Off,
        }
    }
}

/// Maximum number of simultaneous render debug tiles (`1` fullscreen, `2` `2×1`, `3..=4` `2×2`).
pub const MAX_RENDER_DEBUG_TILES: usize = 4;

/// Canonical decoded multi-view render debug selection packed from a `u32` bitmask.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct RenderDebugTiles {
    /// Sanitized bitmask containing at most `4` valid active [`RenderDebugView`] bits.
    pub mask: u32,
    /// Active tile count (`0..=4`).
    pub count: u32,
    /// Active views in canonical ascending discriminant order (unused slots are [`RenderDebugView::Off`]).
    pub views: [RenderDebugView; MAX_RENDER_DEBUG_TILES],
}

impl RenderDebugTiles {
    /// Decodes a `u32` bitmask into up to `4` tiles in deterministic ascending enum order.
    #[must_use]
    pub const fn from_mask(raw_mask: u32) -> Self {
        let mut views = [RenderDebugView::Off; MAX_RENDER_DEBUG_TILES];
        let mut count = 0usize;
        let mut clean_mask = 0u32;
        let mut i = 0usize;
        while i < RenderDebugView::ALL_ACTIVE.len() {
            let v = RenderDebugView::ALL_ACTIVE[i];
            let bit = v.bit();
            if (raw_mask & bit) != 0 && count < MAX_RENDER_DEBUG_TILES {
                views[count] = v;
                clean_mask |= bit;
                count += 1;
            }
            i += 1;
        }
        Self {
            mask: clean_mask,
            count: count as u32,
            views,
        }
    }

    /// Constructs a `0`-tile (`Off`) or `1`-tile fullscreen selection from a single view.
    #[inline]
    #[must_use]
    pub const fn from_single(view: RenderDebugView) -> Self {
        Self::from_mask(view.bit())
    }

    /// Returns `true` when no debug view is enabled.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.count == 0
    }

    /// Returns the first active view (or [`RenderDebugView::Off`] when empty).
    #[inline]
    #[must_use]
    pub const fn primary_view(self) -> RenderDebugView {
        if self.count == 0 {
            RenderDebugView::Off
        } else {
            self.views[0]
        }
    }

    /// Packs the 4 tile view discriminants into `v0 | (v1 << 8) | (v2 << 16) | (v3 << 24)`.
    #[inline]
    #[must_use]
    pub const fn packed_views(self) -> u32 {
        (self.views[0] as u32)
            | ((self.views[1] as u32) << 8)
            | ((self.views[2] as u32) << 16)
            | ((self.views[3] as u32) << 24)
    }

    /// Returns `true` if `view` is present in any active tile.
    #[inline]
    #[must_use]
    pub const fn contains(self, view: RenderDebugView) -> bool {
        let bit = view.bit();
        bit != 0 && (self.mask & bit) != 0
    }

    /// Returns the `0..4` tile slot index assigned to `view`, if present.
    #[inline]
    #[must_use]
    pub const fn tile_index_of(self, view: RenderDebugView) -> Option<usize> {
        let mut i = 0usize;
        while i < self.count as usize {
            if self.views[i] as u32 == view as u32 {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Returns `true` if at least one quadrant renders normal wet-road SSR shading
    /// (`Off` / empty 4th tile on 3-tile grid, `ShadowAtlas`, or `Overexposure`).
    #[inline]
    #[must_use]
    pub const fn any_normal_ssr_tile(self) -> bool {
        if self.count == 0 || self.count == 3 {
            return true;
        }
        self.contains(RenderDebugView::ShadowAtlas) || self.contains(RenderDebugView::Overexposure)
    }

    /// Returns pixel rectangle `(x, y, w, h)` for `tile_idx` inside a `(width, height)` target.
    #[inline]
    #[must_use]
    pub const fn tile_pixel_rect(
        self,
        tile_idx: usize,
        width: u32,
        height: u32,
    ) -> (u32, u32, u32, u32) {
        const fn at_least_one(v: u32) -> u32 {
            if v == 0 { 1 } else { v }
        }
        let w = at_least_one(width);
        let h = at_least_one(height);
        if self.count <= 1 {
            (0, 0, w, h)
        } else if self.count == 2 {
            let half_w = w / 2;
            if tile_idx == 0 {
                (0, 0, at_least_one(half_w), h)
            } else {
                (half_w, 0, at_least_one(w.saturating_sub(half_w)), h)
            }
        } else {
            let half_w = w / 2;
            let half_h = h / 2;
            let col = tile_idx & 1;
            let row = (tile_idx >> 1) & 1;
            let x = if col == 0 { 0 } else { half_w };
            let y = if row == 0 { 0 } else { half_h };
            let tw = if col == 0 {
                at_least_one(half_w)
            } else {
                at_least_one(w.saturating_sub(half_w))
            };
            let th = if row == 0 {
                at_least_one(half_h)
            } else {
                at_least_one(h.saturating_sub(half_h))
            };
            (x, y, tw, th)
        }
    }
}

/// Deterministic CPU analytical telemetry mirroring `light_cull.wgsl` (`16×8×24`, `63`/cluster).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClusterLightStats {
    /// Number of frustum clusters containing at least 1 local light (out of `3,072`).
    pub active_clusters: u32,
    /// Total written light-index entries across all clusters (capped at `63` per cluster).
    pub total_assignments: u32,
    /// Highest uncapped light count matching any single cluster (`> 63` indicates saturation).
    pub peak_lights_per_cluster: u32,
    /// Number of clusters whose matching local lights exceeded `63`.
    pub overflow_clusters: u32,
    /// Total light-cluster hits dropped by the `63`-light-per-cluster limit.
    pub dropped_assignments: u32,
    /// Number of frustum clusters intersected by each input `local_lights[i]` (uncapped).
    pub light_cluster_hits: Vec<u32>,
}

/// Parameters for [`crate::RenderEngine::begin_clustered_view`], defining one Clustered Forward+
/// camera frustum (main world view or rear-view mirror) whose local lights are culled on GPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusteredViewDesc<'a> {
    /// Column-major 4×4 view matrix matching subsequent `Draw3DState::view_matrix`.
    pub view_matrix: [f32; 16],
    /// Column-major 4×4 D3D7 `[0, 1]` projection matrix matching subsequent `Draw3DState::proj_matrix`.
    pub proj_matrix: [f32; 16],
    /// Target viewport in HDR pixels (may overhang screen edges, clamped identically to `draw_3d`).
    pub pixel_viewport: PixelViewport,
    /// Camera near clip plane in meters (`> 0.0`, floored internally to `0.05`).
    pub near_z: f32,
    /// Camera far clip plane in meters (`> near_z`).
    pub far_z: f32,
    /// World-space zenith/sky hemisphere ambient color (sRGB `[r, g, b, 1]`).
    pub sky_ambient: [f32; 4],
    /// World-space nadir/ground hemisphere ambient color (sRGB `[r, g, b, 1]`).
    pub ground_ambient: [f32; 4],
    /// Unit up direction in the active shading space (`[0, 0, 1]` for world Z-up).
    pub hemi_up: [f32; 3],
    /// Global directional lights (sun, moon, storm lightning; up to 8).
    pub directional_lights: &'a [LightDesc],
    /// Frustum-relevant local point/spot lights culled into the `16×8×24` cluster grid.
    pub local_lights: &'a [LightDesc],
}

/// Parameters for [`crate::RenderEngine::begin_forward_hemi_view`], providing hemisphere ambient
/// plus view-scoped directional and up to 16 local lights without compute cluster culling
/// (used for `CABINES.B3D` 3D cabin interior `Pass 5.5` in cab-local space).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForwardHemiViewDesc<'a> {
    /// Zenith/sky hemisphere ambient color (sRGB `[r, g, b, 1]`).
    pub sky_ambient: [f32; 4],
    /// Nadir/ground hemisphere ambient color (sRGB `[r, g, b, 1]`).
    pub ground_ambient: [f32; 4],
    /// Unit world-up direction expressed in the active shading space (e.g. cab-local space).
    pub hemi_up: [f32; 3],
    /// Global directional lights transformed into the active shading space (up to 8).
    pub directional_lights: &'a [LightDesc],
    /// Nearest local point/spot lights transformed into the active shading space (up to 16).
    pub local_lights: &'a [LightDesc],
}

/// D3D7 material color coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialDesc {
    pub diffuse: [f32; 4],
    pub ambient: [f32; 4],
    pub emissive: [f32; 4],
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self {
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Single D3D7 texture stage configuration (stages `0` and `1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageState {
    pub texture: TextureId,
    pub color_op: u32,
    pub color_arg1: u32,
    pub color_arg2: u32,
    pub alpha_op: u32,
    pub alpha_arg1: u32,
    pub alpha_arg2: u32,
    pub tex_coord_index: u32,
    pub tex_transform_flags: u32,
    pub tex_matrix: [f32; 16],
    pub address_u: TexAddress,
    pub address_v: TexAddress,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mip_enabled: bool,
    pub planar_refl_active: bool,
    pub planar_refl_scale: [f32; 2],
}

impl StageState {
    pub const fn identity_matrix() -> [f32; 16] {
        [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ]
    }

    pub const fn default_stage(stage: usize) -> Self {
        Self {
            texture: TextureId::INVALID,
            color_op: if stage == 0 { 4 } else { 1 },
            color_arg1: 2,
            color_arg2: if stage == 0 { 0 } else { 1 },
            alpha_op: if stage == 0 { 2 } else { 1 },
            alpha_arg1: 2,
            alpha_arg2: if stage == 0 { 0 } else { 1 },
            tex_coord_index: stage as u32,
            tex_transform_flags: 0,
            tex_matrix: Self::identity_matrix(),
            address_u: TexAddress::Wrap,
            address_v: TexAddress::Wrap,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mip_enabled: true,
            planar_refl_active: false,
            planar_refl_scale: [0.0, 0.0],
        }
    }
}

/// Sidecar PBR texture channel presence bitmask (`Draw3DState::pbr_maps.mask` & WGSL `flags2.z >> 20`).
pub const PBR_MAP_NORMAL: u8 = 1 << 0;
pub const PBR_MAP_ROUGHNESS: u8 = 1 << 1;
pub const PBR_MAP_METALLIC: u8 = 1 << 2;
pub const PBR_MAP_EMISSIVE: u8 = 1 << 3;

/// Optional mod sidecar PBR texture handles bound alongside stage-0 albedo (`@group(1)` bindings 4..6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PbrTextureMaps {
    pub normal: TextureId,
    pub roughness_metallic: TextureId,
    pub emissive: TextureId,
    /// Bitmask of active channels (`PBR_MAP_NORMAL | PBR_MAP_ROUGHNESS | PBR_MAP_METALLIC | PBR_MAP_EMISSIVE`).
    pub mask: u8,
}

impl Default for PbrTextureMaps {
    fn default() -> Self {
        Self {
            normal: TextureId::INVALID,
            roughness_metallic: TextureId::INVALID,
            emissive: TextureId::INVALID,
            mask: 0,
        }
    }
}

impl PbrTextureMaps {
    /// Returns `true` when no sidecar PBR map channel is active.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.mask == 0
    }
}

/// Options controlling loading-screen PSO pre-warming in [`crate::RenderEngine::warmup_core_pipelines_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WarmupOptions {
    /// `true` when Classic per-draw lighting (`shading_mode = 1`) is active instead of Clustered Forward+.
    pub classic_mode: bool,
    /// `true` when mod sidecar PBR maps are present and `HAS_PBR_MAPS = true` PSO variants should be warmed.
    pub warm_pbr_maps: bool,
}

/// Complete per-draw state for submitting a 3D or `XYZRHW` D3D7 draw call.
#[derive(Debug, Clone)]
pub struct Draw3DState {
    pub primitive: PrimitiveType,
    pub is_rhw: bool,
    pub has_normal: bool,
    pub has_diffuse: bool,
    pub has_specular: bool,

    pub pixel_viewport: PixelViewport,
    pub logical_viewport: LogicalViewport,
    pub hud_xform: HudTransform,

    pub world_matrix: [f32; 16],
    pub view_matrix: [f32; 16],
    pub proj_matrix: [f32; 16],

    pub z_enable: bool,
    pub z_write_enable: bool,
    pub z_func: CompareFunc,
    pub cull_mode: CullMode,
    pub fill_mode: FillMode,

    pub alpha_blend_enable: bool,
    pub src_blend: BlendFactor,
    pub dst_blend: BlendFactor,

    pub alpha_test_enable: bool,
    pub alpha_func: CompareFunc,
    pub alpha_ref: u8,
    pub color_key_enable: bool,

    pub lighting_enable: bool,
    pub color_vertex: bool,
    pub diff_mat_src: u32,
    pub amb_mat_src: u32,
    pub emis_mat_src: u32,
    pub global_ambient: [f32; 4],
    pub material: MaterialDesc,
    pub light_count: usize,
    pub lights: [LightDesc; MAX_SHADER_LIGHTS],

    pub fog_enable: bool,
    pub fog_mode: u32,
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_density: f32,
    pub fog_color: [f32; 4],

    pub specular_enable: bool,
    pub tex_factor: [f32; 4],
    /// Per-draw sRGB RGBA tint multiplied into vertex color on the GPU (used for
    /// palette-decoupled unlit static slabs; `[1, 1, 1, 1]` by default).
    pub unlit_tint_rgba: [f32; 4],
    /// Semantic surface metadata (`SurfaceClass`, `SurfaceFlags`, PBR parameters).
    pub semantic_material: crate::semantic_material::SemanticMaterial,
    /// Opt-in MSAA alpha-to-coverage for `OpaqueCutout` foliage/fences (active strictly when
    /// `msaa_samples > 1`; automatically degrades to fragment `discard` at `1x`).
    pub alpha_to_coverage: bool,
    /// Optional mod sidecar PBR maps (`*_normal.png`, packed `*_roughness.png`/`*_metallic.png`, `*_emissive.png`).
    pub pbr_maps: PbrTextureMaps,
    pub stages: [StageState; MAX_TEXTURE_STAGES],
}

impl Default for Draw3DState {
    fn default() -> Self {
        let id = StageState::identity_matrix();
        Self {
            primitive: PrimitiveType::TriangleList,
            is_rhw: false,
            has_normal: false,
            has_diffuse: true,
            has_specular: false,
            pixel_viewport: PixelViewport::full(800, 600),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 800.0, 600.0),
            hud_xform: HudTransform::default(),
            world_matrix: id,
            view_matrix: id,
            proj_matrix: id,
            z_enable: true,
            z_write_enable: true,
            z_func: CompareFunc::LessEqual,
            cull_mode: CullMode::Ccw,
            fill_mode: FillMode::Solid,
            alpha_blend_enable: false,
            src_blend: BlendFactor::One,
            dst_blend: BlendFactor::Zero,
            alpha_test_enable: false,
            alpha_func: CompareFunc::Always,
            alpha_ref: 0,
            color_key_enable: true,
            lighting_enable: false,
            color_vertex: true,
            diff_mat_src: 1,
            amb_mat_src: 0,
            emis_mat_src: 0,
            global_ambient: [0.0, 0.0, 0.0, 1.0],
            material: MaterialDesc::default(),
            light_count: 0,
            lights: [LightDesc::default(); MAX_SHADER_LIGHTS],
            fog_enable: false,
            fog_mode: 0,
            fog_start: 0.0,
            fog_end: 1.0,
            fog_density: 1.0,
            fog_color: [0.0, 0.0, 0.0, 1.0],
            specular_enable: false,
            tex_factor: [1.0, 1.0, 1.0, 1.0],
            unlit_tint_rgba: [1.0, 1.0, 1.0, 1.0],
            semantic_material: crate::semantic_material::SemanticMaterial::default(),
            alpha_to_coverage: false,
            pbr_maps: PbrTextureMaps::default(),
            stages: [StageState::default_stage(0), StageState::default_stage(1)],
        }
    }
}

/// Source texture selection for batched 2D HUD/sprite quad submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quad2DSource {
    /// Solid untextured colored quad.
    Solid,
    /// Uploaded texture handle.
    Texture(TextureId),
    /// Native-resolution scene snapshot captured via `snapshot_scene`.
    GrabbedScene,
}

/// Batch description for `draw_2d_quads` (matching `Flush2DQuadBatch`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Draw2DBatchDesc {
    pub source: Quad2DSource,
    pub filter: FilterMode,
    pub color_key: bool,
    pub sharp_2d: bool,
    pub output_box: ScissorRect,
    pub logical_width: u32,
    pub logical_height: u32,
}

/// Explicit mipmap level descriptor for texture uploads.
#[derive(Debug, Clone, Copy)]
pub struct TextureMipLevel<'a> {
    pub width: u32,
    pub height: u32,
    pub pitch: usize,
    pub data: &'a [u8],
}

/// Pre-decoded tightly packed `RGBA8` mipmap level (`width * height * 4` bytes).
#[derive(Debug, Clone, Copy)]
pub struct Rgba8MipLevel<'a> {
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

/// Color space of uploaded RGBA8 texture texels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TextureColorSpace {
    /// Hardware sRGB texture (`Rgba8UnormSrgb`) — decoded to linear on sample; CPU mipmaps
    /// average RGB in linear light while averaging alpha linearly.
    Srgb,
    /// Linear/unorm texture (`Rgba8Unorm`) — sampled verbatim (2D UI, fonts, `V8U8`, data).
    #[default]
    Linear,
}

/// Options for uploading a retail-format texture into `RenderEngine`.
#[derive(Debug, Clone, Copy)]
pub struct TextureUploadDesc<'a> {
    pub format: PixelFormat,
    pub color_key: Option<u32>,
    pub palette: Option<&'a [[u8; 4]; 256]>,
    pub generate_mipmaps: bool,
    pub color_space: TextureColorSpace,
}

/// Draw descriptor for depth-only shadow caster submission (`draw_shadow_3d` / `draw_shadow_3d_static`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowDrawDesc {
    /// Column-major 4×4 model-to-world matrix.
    pub world_matrix: [f32; 16],
    pub primitive: PrimitiveType,
    pub cull_mode: CullMode,
    /// When `Some`, runs the cutout `fs_cutout` alpha-test (`alpha <= 15/255` discard) against this texture.
    pub cutout_texture: Option<TextureId>,
    pub address_u: TexAddress,
    pub address_v: TexAddress,
}

impl Default for ShadowDrawDesc {
    fn default() -> Self {
        Self {
            world_matrix: StageState::identity_matrix(),
            primitive: PrimitiveType::TriangleList,
            cull_mode: CullMode::None,
            cutout_texture: None,
            address_u: TexAddress::Wrap,
            address_v: TexAddress::Wrap,
        }
    }
}

#[cfg(test)]
mod phase5_type_tests {
    use super::*;

    #[test]
    fn reflection_quality_and_debug_view_cycling_match_phase5_contract() {
        assert!(!ReflectionQuality::Off.is_enabled());
        assert_eq!(ReflectionQuality::Off.cubemap_resolution(), 0);
        assert_eq!(ReflectionQuality::Off.mip_count(), 0);
        assert_eq!(ReflectionQuality::Off.shader_flags(), 0);

        assert!(ReflectionQuality::Low.is_enabled());
        assert_eq!(ReflectionQuality::Low.cubemap_resolution(), 64);
        assert_eq!(ReflectionQuality::Low.mip_count(), 7);
        assert_eq!(ReflectionQuality::Low.shader_flags() & 0b0110, 0);
        assert_ne!(ReflectionQuality::Low.shader_flags() & 0b1001, 0);

        assert_eq!(ReflectionQuality::Medium.cubemap_resolution(), 64);
        assert_eq!(ReflectionQuality::Medium.shader_flags(), 0b1111);
        assert_eq!(ReflectionQuality::High.cubemap_resolution(), 128);
        assert_eq!(ReflectionQuality::High.mip_count(), 8);
        assert_eq!(ReflectionQuality::Ultra.cubemap_resolution(), 128);

        assert_eq!(ReflectionQuality::Off.ssr_scale_divisor(), None);
        assert_eq!(ReflectionQuality::Low.ssr_scale_divisor(), None);
        assert_eq!(ReflectionQuality::Medium.ssr_scale_divisor(), None);
        assert_eq!(ReflectionQuality::High.ssr_scale_divisor(), Some(2));
        assert_eq!(ReflectionQuality::Ultra.ssr_scale_divisor(), Some(1));

        let mut v = RenderDebugView::Off;
        let expected = [
            RenderDebugView::LightClusterHeatmap,
            RenderDebugView::LinearDepth,
            RenderDebugView::ShadowCascades,
            RenderDebugView::ShadowAtlas,
            RenderDebugView::PuddleMask,
            RenderDebugView::Roughness,
            RenderDebugView::Normals,
            RenderDebugView::SSRConfidence,
            RenderDebugView::AmbientOcclusion,
            RenderDebugView::Overexposure,
            RenderDebugView::Off,
        ];
        for exp in expected {
            v = v.next();
            assert_eq!(v, exp);
        }

        // RenderDebugTiles caps at 4 active views in ascending canonical enum order.
        let raw_mask = RenderDebugView::Overexposure.bit()
            | RenderDebugView::Normals.bit()
            | RenderDebugView::LinearDepth.bit()
            | RenderDebugView::PuddleMask.bit()
            | RenderDebugView::AmbientOcclusion.bit();
        let tiles = RenderDebugTiles::from_mask(raw_mask);
        assert_eq!(tiles.count, 4);
        assert_eq!(
            tiles.views,
            [
                RenderDebugView::LinearDepth,
                RenderDebugView::PuddleMask,
                RenderDebugView::Normals,
                RenderDebugView::AmbientOcclusion,
            ]
        );
        assert!(!tiles.contains(RenderDebugView::Overexposure));
        assert_eq!(tiles.tile_pixel_rect(0, 100, 80), (0, 0, 50, 40));
        assert_eq!(tiles.tile_pixel_rect(3, 100, 80), (50, 40, 50, 40));

        let two = RenderDebugTiles::from_mask(
            RenderDebugView::Normals.bit() | RenderDebugView::Overexposure.bit(),
        );
        assert_eq!(two.count, 2);
        assert_eq!(two.tile_pixel_rect(0, 100, 80), (0, 0, 50, 80));
        assert_eq!(two.tile_pixel_rect(1, 100, 80), (50, 0, 50, 80));
        assert!(two.any_normal_ssr_tile());
    }

    #[test]
    fn auto_render_scale_thresholds() {
        assert_eq!(resolve_auto_render_scale(640, 480), 1.00);
        assert_eq!(resolve_auto_render_scale(1920, 1080), 1.00);
        assert_eq!(resolve_auto_render_scale(1080, 1920), 1.00);
        assert_eq!(resolve_auto_render_scale(1921, 1080), 0.85);
        assert_eq!(resolve_auto_render_scale(2560, 1440), 0.85);
        assert_eq!(resolve_auto_render_scale(1080, 2400), 0.85);
        assert_eq!(resolve_auto_render_scale(2561, 1440), 0.67);
        assert_eq!(resolve_auto_render_scale(3024, 1964), 0.67);
        assert_eq!(resolve_auto_render_scale(3440, 1440), 0.67);
        assert_eq!(resolve_auto_render_scale(3840, 2160), 0.67);
        assert!(!RenderConfig::default().auto_render_scale);
    }
}
