# Modular 3D Vehicles Authoring Guide (`vehicles/<id>/`)

OpenKOR supports self-contained, zero-conflict modular vehicle packages under `vehicles/<id>/` (mounted through `Vfs` / `--mod-dir`). Adding a new folder appends a drivable `car`, `lorry`, or `tractor` (4- or 6-wheel rig) without modifying any retail files or `TRUCK.INI`. Naming `<id>` after an existing retail vehicle (e.g. `vehicles/Zil/`) creates an opt-in Modern override that automatically reverts to vanilla `TRUCKS.B3D` when `GraphicsPreset::Classic` is active.

---

## 1. Package Layout

```text
<mod_dir>/vehicles/<id>/
├── vehicle.ini        # Required manifest (schema_version = 1, UTF-8)
├── exterior.glb       # Required 3D exterior mesh (glTF 2.0 binary, PNG textures)
├── preview.png        # Optional CB Radio preview thumbnail (aspect-fitted)
├── cabin.glb          # Optional paired 3D interior cabin (space = vehicle)
└── cabin.ini          # Optional paired cabin manifest (see docs/CABIN_3D_AUTHORING.md)
```

- **`<id>`**: ASCII `[a-zA-Z0-9_-]`, `1..=29` bytes (fits retail 30-byte `type_name`).
- **Textures**: Embedded PNG only (`openkor-formats::png`). Never embed JPEG/WebP/KTX2 directly — `tools/adapt_vehicle_to_openkor.py` converts donor textures to PNG automatically.
- **Resource caps**: `<= 64 MiB` `.glb`, `<= 250,000` vertices, `<= 16` textures, `<= 4096×4096` per texture.

---

## 2. `vehicle.ini` Schema (`schema_version = 1`)

```ini
[VEHICLE]
schema_version = 1
inherit = Daf               ; Required retail template (e.g. Zil, Daf, Kamaz, BmwM5)
category = tractor          ; Required: car | lorry | tractor
display_name = Scania R500  ; Optional (defaults to <id>)
model = exterior.glb        ; Optional relative path (default: exterior.glb)
preview = preview.png       ; Optional relative path (default: preview.png)
scale = 1.0                 ; Optional uniform scale (0.01..100.0)
offset = 0.0, 0.0, 0.0      ; Optional OpenKOR Z-up offset in meters

[PHYSICS]
mass_kg = 9500              ; Optional (100..100000)
power_hp = 500              ; Optional (20..5000); scales max_torque + CB Radio HP
top_speed_kmh = 125         ; Optional (30..400); scales final_drive + drivetrain curves
gear_count = 8              ; Optional (1..14); interpolates monotonic ratios if expanded
wheel_radius = 0.54         ; Optional (0.15..2.0); defaults to probed Wheel0..5 radius
hitch_pos = 0.0, -2.1, 1.2  ; Optional; overrides probed Hitch Empty
eye_pos = -0.6, 1.4, 2.1    ; Optional; overrides probed Cam_Driver Empty

[ECONOMY]
price = 95000               ; Optional purchase price in USD (0..10000000)
payload_kg = 18500          ; Optional payload capacity in kg (0..200000)
buyable = true              ; Default: true (available in F11 + CB Radio at all dealers)
ai_traffic = false          ; Default: false (keeps world_rng 100% vanilla)

[PAINT]
material = CabPaint         ; Material name substring tinted by paint presets (default: CabPaint)
preset.0 = 0.88, 0.88, 0.88 ; 1..=6 sRGB presets (0..1 or 0..255)
preset.1 = 0.78, 0.16, 0.14
preset.2 = 0.16, 0.34, 0.62

[LIGHTS]
headlight_color = 1.0, 0.96, 0.88
headlight_range = 95.0      ; Meters (10..300)

[AUDIO]
sound_profile = Daf         ; Parsed & reserved for Stage 2 (Stage 1 inherits template audio)

[CABIN]
model = cabin.glb           ; Optional (auto-detected if vehicles/<id>/cabin.glb exists)
ini = cabin.ini             ; Optional (auto-detected if vehicles/<id>/cabin.ini exists)
```

---

## 3. `exterior.glb` Semantic Nodes

All coordinates are converted from glTF Y-up (`X_ok = x, Y_ok = -z, Z_ok = y`) into OpenKOR Z-up meters (`+X` right, `+Y` forward, `+Z` up).

| Node Name | Role | Required |
|---|---|---|
| `Wheel0`..`Wheel3` (or `Wheel0`..`Wheel5`) | Animated steering/spinning wheel meshes. Centered around their AABB hub automatically on upload. For 6-wheel rigs: `Wheel0/1` (`+Y`, front), `Wheel2..5` (`-Y`, rear), even `X <= 0`, odd `X >= 0`. | Recommended (`4` or `6`; `8` rejected in Stage 1) |
| `Cab` / `CabBody` | Optional suspended cab subtree receiving chassis `rock_x` / `rock_y` pitch/roll while wheels stay grounded. | Optional |
| `Glass_Ext` | Exterior translucent glass drawn in Pass 7 (`PostSsr1x`) strictly after `ExteriorInterior`. Skipped in shadow passes. | Optional |
| `ExteriorInterior` | Low-detail interior visible through `Glass_Ext` from 3rd-person / mirrors / `EnvProbe`. Automatically hides `Cabin3dBank`'s duplicate interior LOD when present. | Optional |
| `Light_Head*`, `Light_Tail*`, `Light_Brake*`, `Light_Reverse*` | Emissive light lens meshes toggled live with vehicle electrical state. | Optional |
| `*_dmg0` / `*_dmg1` / `*_dmg2` (e.g. `Hood_dmg1`, `DoorL_dmg2`, `Rear_dmg1`) | Optional staged damage meshes switched by front/rear/left/right damage slots. | Optional |
| `Hitch` / `FifthWheel` | Empty marker setting fifth-wheel tractor hitch point. | Optional |
| `Cam_Driver` | Empty marker setting driver eye origin. | Optional |
| `MirrorL`, `MirrorR` | Empty markers setting left/right side-mirror camera origins. | Optional |
| `Lamp_HeadL/R`, `Lamp_TailL/R`, `Lamp_BrakeL/R`, `Lamp_ReverseL/R` | Empty markers (`+Y` forward) driving real headlight beams, Clustered Forward+ brake/reverse point lights, and glares. | Optional |

---

## 4. Converting Donor Assets (ETS2 / BeamNG / Sketchfab)

Use [`tools/adapt_vehicle_to_openkor.py`](../tools/adapt_vehicle_to_openkor.py) via Blender CLI:

```bash
blender --background --python tools/adapt_vehicle_to_openkor.py -- \
  --preset ets2 \
  --input ~/models/scania_r500.fbx \
  --output-dir ~/ht2_mods/my_pack/vehicles/scania_r500 \
  --id scania_r500 \
  --inherit Daf \
  --category tractor \
  --display-name "Scania R500" \
  --mass-kg 9500 \
  --power-hp 500 \
  --price 95000 \
  --payload-kg 18500
```

Launch OpenKOR with `--mod-dir ~/ht2_mods/my_pack`, spawn via `F11` or order via CB Radio (`F5`), and iterate live using **`Ctrl+F5`** (reloads `Vehicle3dBank`, `Cabin3dBank`, `materials.ini`, and `preview.png` thumbnails atomically).

---

## 5. Saves & Compatibility

- Vanilla `.pl1` saves with no modular vehicles omit the `OKOR_VEH` CFBF stream completely and remain **100% byte-identical** to retail `v8.0`.
- Saves referencing modular vehicles append a compact `OKOR_VEH` stream mapping saved `CarType` and `VehicleDescr` indices to string `<id>` + `inherit` fallbacks. Adding/reordering mods remaps seamlessly; removing a mod falls back cleanly to its `inherit` retail vehicle (`sub_variant = 0`) with a non-fatal warning.
