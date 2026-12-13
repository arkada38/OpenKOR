//! Pure-Rust headless fading point-light manager (`WobFader` / `"ThrowLamp"`,
//! `src/truck/world_objects.cpp:154-217, 1174-1232`).
//!
//! Strictly Layer 2 headless (`#![forbid(unsafe_code)]`, zero global state).

use openkor_formats::b3d::B3dLightKind;
use openkor_math::Vec3;

use crate::graph::SceneGraph;
use crate::ids::{ClusterId, NodeId};

// Exact retail IEEE-754 constants from `src/truck/world_objects.cpp:1176,1190-1191`
// and `src/engine/game_globals.cpp` (`Ht2_Global_650978`, `Ht2_Global_650974`).
const MIN_STRENGTH: f32 = 0.05_f32;
const K_GREEN: f32 = f32::from_bits(0x3f70_f0e9); // 0.941176f
const K_BLUE: f32 = f32::from_bits(0x3f3e_bebe); // 0.745098f

/// Spawn descriptor passed to host light constructors by [`FaderList::start_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaderSpawnDesc {
    pub pos: Vec3,
    /// Retail `SceLightNode::f108[0..3]` RGB color (`[k, k * K_GREEN, k * K_BLUE]`).
    pub rgb: [f32; 3],
    /// Retail `SceLightNode::color84[0..4]` (`[1.0, 0.0, atten_quad, 1.0]`).
    pub color: [f32; 4],
}

/// Single active `"ThrowLamp"` fading point light parameterized by handle type `H`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaderEntry<H> {
    pub light_node: H,
    pub pos: Vec3,
    pub duration: f32,
    pub start_time: f32,
}

/// Type alias preserving the `SceneGraph` [`NodeId`] fader record name.
pub type FaderLight = FaderEntry<NodeId>;

/// Handle-generic fading light list (`g_faders` / `g_faders6f66b0`), usable over
/// both `SceneGraph` (`NodeId`) and transitional host light handles (`i32`).
#[derive(Debug, Clone)]
pub struct FaderList<H> {
    faders: Vec<FaderEntry<H>>,
}

impl<H> Default for FaderList<H> {
    fn default() -> Self {
        Self { faders: Vec::new() }
    }
}

impl<H: Copy> FaderList<H> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.faders.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.faders.is_empty()
    }

    #[must_use]
    pub fn entries(&self) -> &[FaderEntry<H>] {
        &self.faders
    }

    /// Evaluates retail `Fader_Start` / `Fader_Construct` thresholds (`!(strength >= 0.05f)`
    /// NaN-safe reject, `1.0f` clamp, retail RGB scaling) and invokes `spawn_light` to
    /// allocate a handle. Returns `None` if rejected or `spawn_light` returns `None`.
    pub fn start_with<F>(
        &mut self,
        pos: Vec3,
        strength: f32,
        duration: f32,
        atten_quad: f32,
        now_time: f32,
        spawn_light: F,
    ) -> Option<H>
    where
        F: FnOnce(FaderSpawnDesc) -> Option<H>,
    {
        if strength.is_nan() || strength < MIN_STRENGTH {
            return None;
        }
        let k = if strength > 1.0 { 1.0 } else { strength };
        let desc = FaderSpawnDesc {
            pos,
            rgb: [
                k,
                (f64::from(k) * f64::from(K_GREEN)) as f32,
                (f64::from(k) * f64::from(K_BLUE)) as f32,
            ],
            // Retail `Fader_Construct`: `color84 = [1.0, 0.0, atten_quad, 1.0]`, `i140 = 1`.
            color: [1.0, 0.0, atten_quad, 1.0],
        };
        let handle = spawn_light(desc)?;
        self.faders.push(FaderEntry {
            light_node: handle,
            pos,
            duration,
            start_time: now_time,
        });
        Some(handle)
    }

    /// Steps all active faders at `now_time` (`Faders_Step` / `Fader_Step`), invoking
    /// `on_event(handle, Some(alpha))` for live entries and `on_event(handle, None)` for expired ones.
    /// Guards `duration <= 0.0` so zero/negative durations expire cleanly without `0/0` NaN.
    pub fn step_with<F>(&mut self, now_time: f32, mut on_event: F) -> usize
    where
        F: FnMut(H, Option<f32>),
    {
        let mut expired = 0;
        let mut keep = Vec::with_capacity(self.faders.len());
        for fader in self.faders.drain(..) {
            let is_expired = if fader.duration.is_nan() || fader.duration <= 0.0 {
                true
            } else {
                let x =
                    (f64::from(now_time) - f64::from(fader.start_time)) / f64::from(fader.duration);
                if x > 1.0 || x.is_nan() {
                    true
                } else {
                    on_event(fader.light_node, Some((1.0 - x) as f32));
                    false
                }
            };
            if is_expired {
                on_event(fader.light_node, None);
                expired += 1;
            } else {
                keep.push(fader);
            }
        }
        self.faders = keep;
        expired
    }

    /// Detaches and destroys all active faders (`Faders_DeleteAll`).
    pub fn clear_with<FD>(&mut self, mut destroy_light: FD)
    where
        FD: FnMut(H),
    {
        for fader in self.faders.drain(..) {
            destroy_light(fader.light_node);
        }
    }
}

/// Manages active `"ThrowLamp"` point lights attached to a [`SceneGraph`]
/// (replaces retail intrusive list `g_faders` / `g_faders6f66b0`).
#[derive(Debug, Default, Clone)]
pub struct FaderManager {
    inner: FaderList<NodeId>,
}

impl FaderManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[must_use]
    pub fn faders(&self) -> &[FaderLight] {
        self.inner.entries()
    }

    /// Spawns a `"ThrowLamp"` global-pass point light (`Fader_Start` / `Fader_Construct`,
    /// `world_objects.cpp:1174-1232`) and attaches it to `lights_container` (if provided).
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        graph: &mut SceneGraph,
        cluster: ClusterId,
        lights_container: Option<NodeId>,
        pos: Vec3,
        strength: f32,
        duration: f32,
        atten_quad: f32,
        now_time: f32,
    ) -> Option<NodeId> {
        self.inner
            .start_with(pos, strength, duration, atten_quad, now_time, |desc| {
                let light_node = graph.spawn_dynamic_light(
                    cluster,
                    "ThrowLamp",
                    B3dLightKind::Point,
                    desc.pos,
                    Vec3::ZERO,
                    desc.color,
                    desc.rgb,
                    true,
                );
                if let Some(container) = lights_container {
                    graph.attach_child(container, 0, light_node);
                }
                Some(light_node)
            })
    }

    /// Steps all active faders at `now_time` (`Faders_Step` / `Fader_Step`).
    pub fn step(&mut self, graph: &mut SceneGraph, now_time: f32) -> usize {
        self.inner.step_with(now_time, |node, alpha| match alpha {
            Some(a) => {
                graph.set_light_alpha(node, a);
            }
            None => {
                graph.destroy_dynamic_node(node);
            }
        })
    }

    /// Detaches and tombstones all active `"ThrowLamp"` lights (`Faders_DeleteAll`).
    pub fn clear(&mut self, graph: &mut SceneGraph) {
        self.inner.clear_with(|node| {
            graph.destroy_dynamic_node(node);
        });
    }
}
