# rust-world Specification (Delta: modular-vehicles)

## ADDED Requirements

### Requirement: Deterministic VFS Discovery, Physics Synthesis, and `CarModelRuntime` Generation
`openkor-world` SHALL deterministically scan `vehicles/*/vehicle.ini` via `Vfs` (`BTreeMap` by lowercase `<id>`, `active_count < 1000`), synthesize `CarTypeRecord` physics (from `inherit`, scaled torque/speed/gears, `.glb` wheel/axle suspension, 8-corner `pts_a` / 6-plane AABB hull, `Hitch`, `Cam_Driver`, `MirrorL/R`, `Lamp_*`) and `CarModelRuntime` (`IDENTITY` frame, `wheel_frames_272`, `has_cluster_984[0..6]`) for appended mods while keeping retail overrides `Classic`-safe.

#### Scenario: Appended and overridden mod vehicles boot with valid wheel hubs, collision planes, and paint slots
- **WHEN** a VFS overlay mounts `vehicles/kamaz_custom/` (`inherit = Zil`, 6 symmetric wheels, 3 paint presets) and `vehicles/zil/` (override) atop retail `vehicle.tech`
- **THEN** retail indices `0..retail_count` and `type_groups[1..=7]` stay untouched, `kamaz_custom` appends at `retail_count` with synthesized `CarModelRuntime` (`wheel_frames_272`, `has_cluster_984[0..3] = true`), valid 6-wheel suspension and 6 AABB collision planes, `zil` preserves `Classic`-safe retail wheel frames, and invalid/asymmetric packs are skipped with warnings

### Requirement: Category-Safe Classification Across Appended Mod Vehicles
`CarTypeCatalog` SHALL keep retail `type_groups[1..=7]` unchanged (`type_groups[0]` updated to total count), expose `category_of(car_type: i32) -> Option<i32>` using `type_groups[1..=7]` for retail `0..type_groups[7]` and `rec.category` for appended mods (`>= type_groups[7]`), and route all runtime class checks (`car_type_class`, `cab/lifecycle`, `cab/drivetrain`, `DmCatalog`, `env`, `vehicle/setup`, `ui_hooks`, HUD, mirrors) through `category_of`.

#### Scenario: Appended tractor and passenger car classify accurately without breaking retail or synthetic tests
- **WHEN** an appended `tractor` and an appended `car` are registered at `>= type_groups[7]`
- **THEN** `category_of` returns `2` for the tractor (never helicopter `5`; eligible for semi-trailer hitching and excluded from F4 car swap) and `0` for the car (passenger F3 HUD and car mirrors), while all retail and synthetic `type_groups` tests stay bit-exact

### Requirement: Dynamic CB Radio, Dealer, `F11`, and `ai_traffic` Gating
`openkor-world` and `openkor-ai` SHALL register mod `VehicleDescr` entries with explicit `is_mod_buyable` and `allow_ai_traffic` flags (re-registered after every `AiWorld::initialize`, cloning `trailer_indices` for tractors, rebuilding `CatalogAiCache` after catalog boot), allowing `buyable = true` mods in `F11` and CB Radio ordering at any dealer without perturbing `world_rng` when `ai_traffic = false`.

#### Scenario: Buyable mod vehicle is orderable via CB Radio in new and loaded saves without perturbing AI RNG
- **WHEN** a mod tractor sets `buyable = true` and `ai_traffic = false` and `AiWorld::initialize` runs across SP/MP transitions
- **THEN** it remains orderable at legal dealers and mafia via CB Radio with accurate price/power/payload/color count and trailer compatibility, appears in `DmCatalog` (`F11`), and never spawns in AI traffic or shifts `world_rng`

### Requirement: Conditional CFBF `OKOR_VEH` Save-Slot Remapping and Safe Fallback
`pl1_save` and `NativeWorldHost` SHALL write an optional CFBF stream `OKOR_VEH` (`[CAR_TYPES]` and `[VEHICLE_DESCRS]`) inside a `.pl1` save slot only when the save references mod vehicles, remapping `ANM` `type_and_variant` and all `XAI` `TotlStream` subchunks (`Pveh`, `Sveh`, `PresentSubchunk::Vhcl`, both `vehicle_a` and `vehicle_b`) by `vehicle_id` on load and falling back safely to `inherit` (with `sub_variant` reset) if a mod is removed, keeping vanilla `.pl1` saves byte-identical.

#### Scenario: Reordered or removed vehicle mods remap parked, ordered, and player vehicles safely
- **WHEN** a session with a player-owned and a dealer-ordered mod vehicle saves to `.pl1`, then reloads once with another mod inserted alphabetically ahead of it and once with the mod unmounted, alongside a vanilla save
- **THEN** the vanilla `.pl1` omits `OKOR_VEH` byte-identically, the reordered load remaps both player and `PresentSubchunk::Vhcl` vehicles cleanly, and the unmounted load substitutes `inherit` with valid `sub_variant = 0` and a non-fatal warning
