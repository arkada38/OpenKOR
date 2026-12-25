# OpenKOR 3D Cabin Authoring Guide

Complete specification for creating **true 1:1 metric 3D `.glb` truck cabins** for **OpenKOR** (*Hard Truck 2: King of the Road* pure-Rust engine, Deviation `DEV-047`).

Modular 3D cabins are **100% opt-in**:
- Active in Modern presets (`Low` / `Medium` / `High` / `Ultra` / `Custom`).
- Automatically unloaded in `GraphicsPreset::Classic`, which preserves the exact retail `COMMON/CABINES.B3D` interior and 2D mirror layout.
- Zero changes to `TRUCK.INI`, saves (`.pl1`), replays (`.tr`), or simulation physics.

---

## 1. Folder Structure & Discovery

Place each cabin mod under a VFS overlay directory (passed via `--mod-dir /path/to/mod` or inside the game root):

```text
<mod_root>/
  cabins/
    Zil/
      cabin.glb          # Required: binary glTF 2.0 scene (PNG textures only, no Draco)
      cabin.ini          # Optional: schema_version = 1 manifest (defaults apply if omitted)
      paint.png          # Optional: custom paint texture when [PAINT] mode = texture
```

`<Prefix>` matches the retail cabin prefix (case-insensitive via `Vfs`, e.g. `Zil`, `Kamaz`, `Volvo`, `Renault`, `Daf`, `Scania`, `Storm`, `Gazel`, `Bmw`, etc.). Run `uv run python tools/b3d_to_glb.py --game-dir <game> --list` to list all retail prefixes.

---

## 2. Coordinate System & Unified Vehicle Space

OpenKOR uses **right-handed Z-up** coordinates at **1 unit = 1 meter** (identical to Blender's default world space when exporting glTF 2.0 with **+Y Up** enabled):

| Axis | Direction |
|---|---|
| `+X` | Right (passenger side) |
| `-X` | Left (driver side) |
| `+Y` | Forward (toward hood / road ahead) |
| `-Y` | Backward (toward sleeper / trailer) |
| `+Z` | Up (toward roof) |

### Recommended: `space = vehicle` (Unified Metric Vehicle Space)

Set `space = vehicle` in `[CABIN]` (strongly recommended for all new 3D cabins):

- Origin `(0, 0, 0)` matches the exterior vehicle in `COMMON/TRUCKS.B3D` **1:1**.
- Export the exact exterior retail vehicle as a modeling reference cage:
  ```bash
  uv run python tools/b3d_to_glb.py --game-dir /path/to/game --truck Zil -o zil_exterior_ref.glb
  ```
- Import `zil_exterior_ref.glb` into a locked reference collection (`REF_Exterior_Zil`) in Blender and model the interior strictly inside the real exterior cab walls, A-pillars, windshield frame, and mirror brackets (`ZilMirrorLSpace` / `ZilMirrorRSpace`).
- At runtime OpenKOR automatically shifts the 1st-person cab pass by `-vehicle_cam_origin` (the vehicle's retail `OV` eye origin from `vehicle.tech`, e.g. `(-0.580, +1.050, +1.300)` for `Zil`) so the 3D cabin, exterior hood, side mirrors, world horizon, and 3rd-person `ExteriorInterior` (`LOD1`) align with **zero parallax mismatch**.

### Legacy: `space = cab` (Default if omitted)

Origin `(0, 0, 0)` is the driver's eye (`vehicle_cam_origin`). Useful only when editing an exported retail `CABINES.B3D` shell (`tools/b3d_to_glb.py --cabin ZilCab`).

---

## 3. Reserved Node Names & Animation Pivots

Node names are matched **case-insensitively**. Place each animated node's **Object Origin (pivot)** at its physical hinge/shaft center; OpenKOR rotates around the configured local axis (default values shown below, all overridable in `cabin.ini`).

### 3.1 Steering, Gauges & Cabin Controls

| Node Name (aliases) | Role | Default Axis & Range | Manifest Section |
|---|---|---|---|
| `Wheel` (`SteeringWheel`, `Rule`) | Steering wheel (follows 180°–900° user setting) | `Z`, scale `1.0` | `[WHEEL]` |
| `Speed` (`NeedleSpeed`) | Speedometer needle (`0..1`) | `Y`, `0°` → `-240°` | `[GAUGE.SPEED]` |
| `Tacho` (`NeedleTacho`) | Tachometer needle (`0..1`) | `Y`, `0°` → `-240°` | `[GAUGE.TACHO]` |
| `Fuel` (`NeedleFuel`) | Fuel gauge needle (`0..1`) | `Y`, `0°` → `-90°` | `[GAUGE.FUEL]` |
| `Temp` (`NeedleTemp`, `Coolant`) | Coolant temperature needle (`0..1`) | `Y`, `-120°` → `+240°` | `[GAUGE.TEMP]` |
| `Oil` (`NeedleOil`) | Oil pressure needle (`0..1`) | `Y`, `-120°` → `+240°` | `[GAUGE.OIL]` |
| `Air` (`NeedleAir`, `Pressure`) | Pneumatic brake air pressure (`0..1`) | `Y`, `-120°` → `+240°` | `[GAUGE.AIR]` |
| `Pedal_Gas` (`PedalGas`, `GasPedal`, `Throttle`) | Accelerator pedal (`0..1`) | `X`, `0°` → `-18°` | `[PEDAL.GAS]` |
| `Pedal_Brake` (`PedalBrake`, `BrakePedal`) | Brake pedal (`0..1`) | `X`, `0°` → `-18°` | `[PEDAL.BRAKE]` |
| `Pedal_Clutch` (`PedalClutch`, `ClutchPedal`) | Clutch pedal (`0..1`) | `X`, `0°` → `-20°` | `[PEDAL.CLUTCH]` |
| `Shifter` (`Gearshift`, `Gearstick`, `Gear_Lever`) | Gear lever (`R=0.0`, `N=0.5`, `1..9=0.55..1.0`) | `X`, `-8°` → `+16°` | `[SHIFTER]` |
| `Handbrake` (`Handbrake_Lever`, `ParkBrake`) | Parking brake lever (`0` off / `1` on) | `X`, `0°` → `+32°` | `[HANDBRAKE]` |
| `Stalk_Turn` (`TurnStalk`, `Turn_Stalk`) | Turn-signal stalk (signed `-1..+1`) | `Y`, `0°` ± `18°` | `[STALK.TURN]` |
| `Stalk_Wiper` (`WiperStalk`, `Wiper_Stalk`) | Wiper control stalk (`0..1`) | `X`, `0°` → `+18°` | `[STALK.WIPER]` |
| `Wiper0` (`Wiper`), `Wiper1`, `Wiper2`, `Wiper3` | Up to 4 independent wipers | `Y`, `0°` → `-110.4°` | `[WIPERS]`, `[WIPER.0..3]` |

### 3.2 Mirrors, Windshield Rain & Hood

| Node Name (aliases) | Role | Notes |
|---|---|---|
| `MirrorGlassL` (`MirrorL_Glass`) | Left side-mirror live RTT surface | Unlit live rear-view RTT bound automatically. Frustum culling & RTT aspect ratio derive directly from this mesh's 3D bounding box. Map full quad UVs `(0..1, 0..1)`. |
| `MirrorGlassR` (`MirrorR_Glass`) | Right side-mirror live RTT surface | Same as `MirrorGlassL`. Place directly on the exterior right mirror housing (`ZilMirrorRSpace`) for 1:1 perspective distance and size. |
| `Glass` (`Windshield`) | Raindrop & refractive windscreen sheet | Drawn only during rain (`show_glass`). Supply **`TEXCOORD_0`** (raindrop texture UVs) and **`TEXCOORD_1`** (normalized `[0..1]` windshield refraction UVs; auto-synthesized if omitted). |
| `Hood` (`Hood0`), `Hood_dmg1` (`Hood1`), `Hood_dmg2` (`Hood2`) | Optional 3D damage-state hood meshes | Active when `[HOOD] mode = glb` (or auto-selected when present). Set `[HOOD] mode = retail_b3d` to keep the retail `ZilCapot` hood automatically. |

### 3.3 Named Interior Camera Presets (`Cam_*`)

Add **Empty** nodes (`Display As: Arrows`) named `Cam_<Name>` to define smooth switchable interior cameras:

- **Orientation convention**: Local **`+Y`** is the camera's forward look direction and **`+Z`** is up (standard Blender Empty at rotation `(0, 0, 0)` looks straight ahead along `+Y`!).
- **Built-in sort order**: `Cam_Driver` → `Cam_LeanOutL` → `Cam_LeanOutR` → `Cam_Dash` → `Cam_Passenger` → `Cam_Sleeper` → any custom `Cam_*` sorted alphabetically.
- **Runtime controls**:
  - `Ctrl+F6` (or `F11` → Tab 5 → `Камера Каб`): cycle through all `Cam_*` presets with smooth damping.
  - `Ctrl+Shift+F6`: quick lean-out toggle (`Cam_LeanOutL` / `Cam_LeanOutR` ↔ previous view).
  - `Ctrl+Home`: reset to `Cam_Driver` and recenter mouse look.
  - Bare `F6` remains untouched for lossless PNG screenshots.

### 3.4 3rd-Person Exterior Interior (`ExteriorInterior` / `LOD1`)

To support **transparent exterior vehicle glass** in 3rd-person chase and Free Cam views without rendering a 40k-triangle interior from 30 meters away:

- Create an Empty or mesh named **`ExteriorInterior`** (aliases: `Exterior_LOD_Interior`, `LOD1_Interior`, or any `ExteriorInterior_*` prefix) and parent a lightweight **1,000–3,000 triangle** simplified cabin shell (dashboard silhouette, seats, steering wheel, rear wall) beneath it.
- In **1st-person cab view**, `ExteriorInterior` and all its children are **automatically hidden**.
- In **3rd-person / exterior views**, OpenKOR automatically renders **only** the `ExteriorInterior` subtree inside the player's exterior truck (rocking with the truck's suspension and tinted with `CabPaint`), while skipping `Glass`, `MirrorGlassL/R`, `Hood*`, and `Indicator_*`.
- Even `Wheel` and `Prop_*` nodes inside `ExteriorInterior` animate and follow installed upgrades!

### 3.5 Conditional Props (`Prop_*`) & Dashboard Lamps (`Indicator_*`)

- **`Prop_<cond>`**: Lit PBR mesh rendered only while `<cond>` is true (e.g. `Prop_radar_installed`, `Prop_nitro_installed`, `Prop_armor_installed`). Alias: `Radar` / `RadarDetector` = `Prop_radar_installed`.
- **`Indicator_<cond>`**: Unlit self-illuminated dashboard warning lamp rendered only while `<cond>` is true (uses `emissiveFactor` if non-zero, else `baseColorFactor`, unaffected by ambient darkness).

Supported `<cond>` values (case-insensitive):

| Group | Condition Suffixes |
|---|---|
| Electrical & Lights | `ignition`, `headlights` (`lights`), `high_beam` (`highbeam`), `extra_lights`, `parking_lights` (`parking`), `turn_left`, `turn_right`, `hazard`, `wipers_active` (`wipers`) |
| Vehicle State | `fuel_low`, `handbrake` (`park`), `brakes_on` (`brakes`), `reversing` (`reverse`), `damage_high` (`damage`), `trailer`, `auto_gearbox` (`auto`) |
| Gearbox | `gear_r` (`gear:r`), `gear_n` (`gear:n`), `gear_1` .. `gear_9` (`gear:1` .. `gear:9`) |
| Upgrades & Gadgets | `radar_installed` (`radar`), `radar_alert`, `abs_installed` (`abs`), `nitro_installed` (`nitro`), `nitro_active`, `armor_installed` (`armor`), `engine_upgraded` (`engine`) |

---

## 4. PBR Materials, Vertex AO & Night Backlight

OpenKOR follows a **grounded, tactile 2001 atmosphere** (no glossy plastic clearcoat):

- **Albedo**: `baseColorTexture` (sRGB PNG) × `baseColorFactor` × vertex `COLOR_0` (sRGB). Untextured materials are fully supported (automatically paired with a 1×1 white texture so full PBR lighting remains active).
- **Baked Vertex AO (`COLOR_0`)**: Strongly recommended! Bake ambient occlusion into vertex colors (`COLOR_0`) in Blender to ground dashboard crevices, footwells, and seat seams without extra GPU cost.
- **Roughness & Metallic**: glTF packs `G = Roughness`, `B = Metallic`. OpenKOR automatically swizzles `(G, B)` → `(R, G)` linear on load and synthesizes 1×1 linear textures from scalar factors when untextured. Recommended roughness targets:
  - Matte rubber / dash vinyl / floor mat: `0.78 – 0.92`
  - Fabric seats / sleeper cloth / headliner: `0.85 – 0.95`
  - Painted cab metal (`CabPaint`): `0.42 – 0.58`, `metallic = 0.05 – 0.15` (satin industrial paint)
  - Brushed steel / chrome trim / gauge bezels: `0.28 – 0.45`, `metallic = 0.70 – 0.90`
- **Normal Maps**: Tangent-space OpenGL (`+Y` up) PNG normal maps uploaded as linear.
- **Night Dashboard Backlight (`emissiveTexture` / `emissiveFactor`)**:
  - Paint glowing gauge dials, switch symbols, and radio scales into the material's `Emissive` slot.
  - At runtime, OpenKOR gates `emissive` intensity by `backlight_intensity` (night + headlights) multiplied by `[LIGHTING] backlight_gain` (and optional `backlight_day_gain`). When off, the emissive bit is cleanly disabled so dark dials never glow during the day.
  - Optionally enable `[LIGHTING] interior_light = true` to add a soft local cab `PointLight` when headlights are on.
- **Truck Paint Tinting (`[PAINT]`)**:
  - Set `[PAINT] mode = tint` and `material = CabPaint` (substring match on material name) so interior painted pillars, door frames, and hood edges automatically match the player's truck color variant.

---

## 5. Budgets & Validator Limits

Hard safety caps enforced by `openkor-formats::gltf`:

| Limit | Hard Cap | Recommended Target |
|---|---|---|
| `.glb` file size | `64 MiB` | `5 – 20 MiB` |
| Total vertices | `250,000` | `20,000 – 60,000` (1st-person) + `1,000 – 3,000` (`ExteriorInterior`) |
| Total indices | `1,500,000` | `≤ 180,000` |
| Embedded textures | `64` (max `128 MiB` decoded RGBA) | `4 – 12` atlased PNGs (`1024×1024` or `2048×2048`) |
| Nodes | `2,048` | `≤ 120` |
| Compression / Extensions | Standard glTF 2.0 PNG only | **Disable Draco**, **Disable KTX2/WebP**, **Triangles only** |

---

## 6. Complete `cabin.ini` Schema (`schema_version = 1`)

All sections and keys are optional; omit anything that uses defaults.

```ini
[CABIN]
schema_version = 1
model = cabin.glb
space = vehicle                  ; "vehicle" (1:1 TRUCKS.B3D meters) or "cab" (legacy eye=0)
scale = 1.0
offset = 0.0, 0.0, 0.0

[CAMERA]
max_yaw_deg = 180.0              ; >= 179.5 enables full 360-degree wrap-around look
max_pitch_up_deg = 60.0
max_pitch_down_deg = 70.0
eye_offset = 0.0, 0.0, 0.0       ; Additional seat fine-tuning offset (meters)

[LIGHTING]
backlight_gain = 1.4             ; Emissive multiplier when dash backlight is ON
backlight_day_gain = 0.0         ; Optional daytime emissive gain
backlight_color = 0.85, 1.0, 0.72
interior_light = true            ; Optional soft PointLight inside cab when lights are ON
interior_light_pos = 0.0, 1.05, 1.95  ; In [CABIN] space (auto-shifted in space=vehicle)
interior_light_range = 2.6
interior_light_intensity = 0.28

[HOOD]
mode = retail_b3d                ; "retail_b3d", "glb", or "none"

[WIPERS]
mode = glb                       ; "glb", "retail_b3d", or "none"
axis = y                         ; x, y, z, -x, -y, -z
zero_deg = 0.0
sweep_deg = -110.4

[WIPER.0]                        ; Per-wiper overrides (WIPER.0 .. WIPER.3)
axis = y
zero_deg = 0.0
sweep_deg = -95.0

[WHEEL]
axis = z
scale = 1.0

[GAUGE.SPEED]                    ; Also: GAUGE.TACHO, GAUGE.FUEL, GAUGE.TEMP, GAUGE.OIL, GAUGE.AIR
axis = y
zero_deg = 120.0
sweep_deg = -240.0

[PEDAL.GAS]                      ; Also: PEDAL.BRAKE, PEDAL.CLUTCH
axis = x
zero_deg = 0.0
sweep_deg = -18.0

[SHIFTER]
axis = x
zero_deg = -8.0
sweep_deg = 16.0

[HANDBRAKE]
axis = x
zero_deg = 0.0
sweep_deg = 32.0

[STALK.TURN]
axis = y
zero_deg = 0.0
sweep_deg = 18.0

[STALK.WIPER]
axis = x
zero_deg = 0.0
sweep_deg = 18.0

[PAINT]
mode = tint                      ; "none", "tint", or "texture" (uses loose paint.png)
material = CabPaint              ; Case-insensitive substring matched against glTF material names
```

---

## 7. Blender 5.x Export & Live Hot-Reload Workflow

1. **Hide reference cage before export**: Disable or exclude `REF_Exterior_Zil` (or export **Selected Objects** / **Visible Objects** only) so the retail exterior shell is not embedded into `cabin.glb`.
2. **Apply transforms on static meshes**: `Ctrl+A` → *Rotation & Scale* on static geometry; keep clean local pivots on animated controls (`Wheel`, `Wiper0..2`, needles, pedals, stalks) and `Cam_*` empties.
3. **glTF 2.0 Export Settings (`File → Export → glTF 2.0 (.glb)`)**:
   - Format: **glTF Binary (`.glb`)**
   - Include: **Visible Objects** (with `REF_Exterior_*` hidden)
   - Transform: **+Y Up** (checked — default)
   - Data → Mesh: **UVs**, **Normals**, **Vertex Colors** (checked), **Apply Modifiers** (checked)
   - Data → Material: **Export**, Image Format **PNG**
   - Compression: **OFF** (do NOT enable Draco)
4. **Live iteration inside OpenKOR (zero restarts)**:
   - Launch with `--mod-dir /path/to/your_mod`.
   - Press **`Ctrl+F5`** anytime after exporting from Blender to hot-reload `cabin.glb` + `cabin.ini` atomically (if Blender is mid-write, OpenKOR keeps the previous cabin active without crashing).
   - Or open **`F11` → Tab 5 (Отладка)** and check **`[x] АвтоКаб`** to auto-reload within **0.5 s** every time you export from Blender.
   - Use **`Ctrl+F6`** (`Камера Каб`), **`Ctrl+Shift+F6`** (lean-out), and **`Ctrl+Home`** (reset) to verify every camera preset, mirror angle, gauge needle, and night backlight live!
