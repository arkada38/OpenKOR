# OpenKOR Roadmap (v0.3+)

This document defines the active development roadmap for **OpenKOR** following completion of the pure-Rust `wgpu` Clustered Forward+ rendering modernization (Phases 0–7) and loading/frame-time optimization pass.

---

## Shipped Foundation (v0.1 – v0.2)

- **100% Pure Rust Engine** across 18 crates (`#![forbid(unsafe_code)]`, Edition `2024`, MSRV `1.89`), targeting Windows, Linux, macOS, and Android (`GameActivity`).
- **Retail v8.0 Parity**: Full `.b3d`/`.res`/`.txr`/`.pl1`/`.tr`/CFBF compatibility, fixed-`60 Hz` deterministic physics/AI/economy/scripts, `openkor-oracle` verification, and King Enhanced-compatible UDP multiplayer.
- **Unified Clustered Forward+ `FramePipeline` (Phases 0–7)**: Vulkan/Metal/DX12-only renderer with `Classic` preset, Reversed-Z, native MSAA, HiDPI Auto render scaling, 3D clustered dynamic lights, Sun/Moon CSM + Spot Shadow Atlas, dynamic env cubemap + wet-road SSR puddles, ACES/AgX HDR tone mapping + Bloom + GTAO + FXAA, atmospheric fog & tire smoke, `materials.ini` multi-layer overrides, and optional mod PBR sidecar maps (`*_normal/roughness/metallic/emissive.png`).
- **Loading & Frame-Time Optimization**: Background `.b3d`/`.res` pre-decode, budgeted GPU texture prewarm, staggered CSM far cascades, O(1) room-bounds shadow culling, and persistent shadow-batch caching.

---

## Guiding Principles

1. **Preserve Retail Determinism & Binary Compatibility**: Every presentation, camera, photo, and QoL feature must remain strictly presentation-only — zero changes to `.pl1` saves, `.tr` replays, `TRUCK.INI` keys, multiplayer sync, or `openkor-oracle`.
2. **Keep the 2001 Atmosphere Grounded**: Modern controls, camera feel, and visual polish reinforce *Hard Truck 2: King of the Road* without turning trucks into glossy showroom toys (`Classic` preset stays one toggle away).
3. **Clean Config Separation**: User preferences live in `openkor.ini` (`[GRAPHICS]`, `[DISPLAY]`, `[CAMERA]`, `[HUD]`, `[TOUCH]`); `dev_menu.ini` is strictly for `F11` debug tools and teleport bookmarks.
4. **Zero-Friction Testing & Modding**: Rich built-in cutscenes, repeatable benchmarks, and hot-reload tools make regressions immediately visible and mod authoring fast.

---

## Phase 1 — Driving Feel & Camera (`v0.3`)

- [x] **Full Multi-Turn Steering Wheel (`180°` / `540°` / `720°` / `900°`)**: Presentation-only multi-turn 3D cabin wheel rotation with frame-rate-independent slewing (default `900°`, configurable in `openkor.ini` `[CAMERA]` and Settings UI; `180°` restores retail `±90°`).
- [x] **Mouse & Touch Camera Look (In-Cab & Exterior Chase)**:
  - **In-cab**: Smooth RMB-drag / open-viewport 1-finger touch look (`yaw` + bounded `pitch`) synchronized across world, 3D cabin, and mirrors, middle-click / double-tap instant recenter, gentle auto-return while driving, and optional **Look-to-Apex** steering bias.
  - **Exterior chase**: Orbital mouse / 1-finger touch camera around the truck + mouse-wheel / 2-finger pinch zoom + soft auto-return behind the truck when moving.
- [x] **Cab Camera Inertia & Suspension Feel**: Subtle presentation-only longitudinal/lateral head sway derived from vehicle acceleration (`0–100%` slider in `openkor.ini` `[CAMERA]`, `0%` = Classic rigid cab).
- [ ] **Enhanced Mirror Tuning**: Optional side-mirror FOV / sharpness controls and live mirror quality toggle without altering cabin geometry.
- [ ] **Analog Wheel & Pedal Curves**: Configurable deadzone, steering linearity, and force-feedback gain profiles in `openkor.ini` for steering wheels and modern gamepads.

---

## Phase 2 — Photo Mode (`F7`) & Cinematic Tools (`v0.3`)

- [x] **Photo Mode (`F7`)**:
  - Instant single-player pause (camera-only in multiplayer) with HUD, mirrors, and Dev Menu hidden cleanly.
  - Free-flight camera (`WASD`/arrows/mouse drag, `Space`/`C` vertical, `Shift`/`Alt` speed, `Q`/`E` camera roll `±45°`, scroll wheel / `[` `]` FOV zoom, `R` reset).
  - Presentation-only **Time-of-Day** (`,``/``.`) and **Weather / Rain** (`-``/``=`) overrides restored identically on exit (never mutates saves or simulation weather).
  - Optional 3×3 **Rule-of-Thirds composition grid** (`G`) and toggleable compact HUD bar (`H`).
  - **Native 100% Resolution Capture** (`F6` / `Enter` / `P` / button) to `screenshots/ddphotoNNNN.png`, temporarily promoting `Auto` render scale to `100%` for the capture frame.
- [ ] **Photo Mode Filters & Depth-of-Field**: Optional subtle film grain, vignette, exposure trim, and lightweight bokeh DoF strictly active inside Photo Mode.
- [ ] **Replay Director (`VTR`)**: Free/orbit camera modes and smooth keyframe tracking during `.tr` replay playback.

---

## Phase 3 — Iconic Cutscenes, Dev Scenarios & Benchmarking (`v0.3`)

- [x] **Built-in Showcase Cutscenes & Test Scenarios (`F11` Dev Menu Tab 6)**:
  - Smooth spline-driven fly-throughs with automatic cluster/terrain/sea streaming, weather/time staging, and live telemetry across iconic HT2 landmarks:
    - **Мост возле Бухты** — coastal bay bridge, sea waves, sunrise lighting (`bd`/`be`).
    - **ГЭС возле Южного** — hydroelectric dam & spillway waterfall at golden sunset (`ch`).
    - **Водопад возле Ключей** — mountain springs & rocky waterfall gorge (`bc`).
    - **Алмазный: Карьер и серпантин** — high-altitude quarry (`> 350 m` mountain sky dome, CSM, atmospheric fog, `da`/`aa`).
    - **Южный: Ночной ливень и аэропорт** — rainy 23:00 highway & terminal lighting (SSR wet-road puddles, headlights, Spot Shadow Atlas, `ap`).
    - **Облёт грузовика 360°** — orbital material/lighting showcase cycling day, dusk, and night headlights around the player truck.
    - **Бенчмарк: Стресс-пролёт по локациям** — multi-location streaming & GPU stress tour reporting `Avg FPS`, `1% Low`, and `Max frame ms`.
  - Retains full discovery and execution of external `.scn` test scenarios from VFS (`tests/scenarios`) and local checkout paths.
- [x] **Live Frame-Time & Benchmark Telemetry**: Rolling `Avg FPS`, `1% Low FPS`, and `Max ms` visible during cutscenes and in Dev Menu diagnostics.
- [ ] **Headless / CLI Benchmark Flag (`--benchmark <cutscene>`)**: Automated JSON/CSV frametime report export for CI and local GPU regression tracking.

---

## Phase 4 — Modding UX & Atmospheric Polish (`v0.4`)

- [x] **`materials.ini` & PBR Sidecar Hot Reload (`F11` Dev Menu Tab 5)**: Re-reads stacked `materials.ini` layers via `Vfs`, reclassifies all mounted clusters, and evicts/reloads `*_normal/roughness/metallic/emissive.png` sidecar textures at runtime without restarting.
- [ ] **Volumetric Headlight & Streetlamp Cones**: Subtle fog-weighted volumetric light beams in rainy/night weather (`Classic` unaffected).
- [ ] **Dithered Streaming & LOD Cross-Fade**: Screen-door alpha fade when switching LOD levels or mounting distant clusters to eliminate pop-in.
- [ ] **Custom Music Folder (`music/`)**: Drop-in `.ogg`/`.mp3`/`.flac` playlist support alongside retail soundtrack via `openkor-audio` (`symphonia`).

---

## Phase 5 — Cross-Platform & Accessibility Polish (`v0.4+`)

- [ ] **Full Gamepad & Steam Deck Menu Navigation**: Complete D-pad/stick navigation and button-prompt icons across Main Menu, In-Game Settings, Map, and Photo Mode.
- [ ] **First-Launch Hardware Auto-Preset**: Automatically select a balanced default graphics preset (`Classic` / `Medium` / `High`) based on GPU adapter class when `openkor.ini` does not yet exist.
- [ ] **Android / Vulkan Polish**: Adaptive thermal scaling, touch-friendly Photo Mode controls, and refined touch steering ergonomics.
