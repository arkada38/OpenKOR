# rust-ui Specification (Delta: modern-collision-solver)

## ADDED Requirements

### Requirement: Persistent `[PHYSICS] collision_solver` Preference and CLI Shadowing
`openkor-ui` SHALL define leaf `CollisionPhysicsMode` (`Classic` | `Modern`, default `Modern`) persisted as `[PHYSICS] collision_solver` in `openkor.ini` via `openkor-formats::ini` and `Vfs`, tracked in `OpenKorCliShadow` so transient CLI overrides never clobber disk values, independent of `GraphicsPreset` changes, and leaving `TRUCK.INI` untouched.

#### Scenario: `openkor.ini` round-trips `[PHYSICS] collision_solver` with CLI shadowing and preset isolation
- **WHEN** `OpenKorSettings` parses missing or malformed `[PHYSICS]` (falling back to `Modern`), saves `classic`, applies a CLI override, edits another setting, and switches `GraphicsPreset`
- **THEN** disk persistence preserves `classic` despite the CLI shadow, switching `GraphicsPreset` preserves `collision_solver`, and `TRUCK.INI` receives zero OpenKOR keys.

### Requirement: Live Collision Physics Toggle Row and Dedicated `UiAction`
The shared scrollable Settings panel (`GraphicsPanel` in Main Menu `GraphicsOptions` and in-game `OpenKorGraphics`) SHALL include a `"Физика столкн."` row (`"Современная"` / `"Классическая"`) emitting `UiAction::SetOpenKorCollisionSolver`, clearing any CLI shadow on manual toggle, and resetting to `Modern` on `"ПО УМОЛЧАНИЮ"`.

#### Scenario: User toggles collision physics live or resets defaults in Settings panel
- **WHEN** the user scrolls to `"Физика столкн."` and toggles it via mouse, keyboard, gamepad, or touch, or clicks `"ПО УМОЛЧАНИЮ"`
- **THEN** the row toggles cleanly, emits `UiAction::SetOpenKorCollisionSolver` without disturbing graphics sliders, clears `openkor_cli_shadow.collision_solver`, and `"ПО УМОЛЧАНИЮ"` restores `Modern`.
