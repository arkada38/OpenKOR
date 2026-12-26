## ADDED Requirements

### Requirement: `openkor.ini` `[PHYSICS]` Collision Patches Persistence and UI Toggle
`openkor-ui` SHALL persist `collision_patches` (`bool`, default `true`) in `openkor.ini` under `[PHYSICS]` (`collision_patches=1|0`, never touching `TRUCK.INI`), support non-persistent CLI shadowing, emit `UiAction::SetOpenKorCollisionPatches(bool)`, and expose a preset-independent `"Физика столкн."` (`"Улучш."` / `"Оригинал"`) toggle row in the Graphics/Settings panel.

#### Scenario: Settings roundtrip preserves `[PHYSICS] collision_patches` and protects CLI shadow
- **WHEN** `openkor.ini` is saved and reloaded via `Vfs`, with or without an active `OpenKorCliShadow::override_collision_patches` override
- **THEN** `[PHYSICS] collision_patches` roundtrips losslessly (`1` or `0`), defaults to `true` when absent, and a CLI override does not clobber the persisted disk value until explicitly changed by the user in UI.

#### Scenario: Graphics/Settings panel toggles collision patches live
- **WHEN** the user toggles the `"Физика столкн."` row in either the Main Menu or in-game Graphics/Settings panel
- **THEN** `OpenKorSettings::collision_patches` flips between `true` (`"Улучш."`) and `false` (`"Оригинал"`), persists to `openkor.ini`, emits `UiAction::SetOpenKorCollisionPatches`, and leaves `GraphicsPreset` unchanged.
