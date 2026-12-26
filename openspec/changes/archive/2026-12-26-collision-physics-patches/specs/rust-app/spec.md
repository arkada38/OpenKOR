## ADDED Requirements

### Requirement: Interactive Collision Patches Wiring, CLI Override, and `.tr` Replay Determinism Guard
`openkor-app` SHALL expose `--collision-patches <on|off>` on `openkor` (defaulting to `openkor.ini`, where interactive default is `true`) and `--collision-patches` on `openkor-headless` (default `false`), synchronize `MoverFleet::set_collision_patches` across session lifecycle transitions and UI toggles, and force `false` during `.tr` replay playback or recording.

#### Scenario: Live toggle updates simulation and `.tr` replay forces retail determinism
- **WHEN** an interactive `LiveGameSession` starts with default settings, receives `UiAction::SetOpenKorCollisionPatches(false)`/`(true)`, and later enters and exits `.tr` replay playback or recording
- **THEN** `MoverFleet::collision_patches()` tracks the live toggle during normal play, is forced to `false` for the entire duration of `.tr` playback or recording (ignoring mid-replay UI toggles), and restores the user's preference once playback ends or recording finalizes.

#### Scenario: CLI flags validate values and honor headless retail default
- **WHEN** `openkor` is invoked with `--collision-patches off` or `--collision-patches on`, or `openkor-headless` is invoked without `--collision-patches`
- **THEN** `openkor` validates the flag (rejecting invalid tokens) and overrides the session without clobbering `openkor.ini`, while `openkor-headless` defaults to `collision_patches = false`.
