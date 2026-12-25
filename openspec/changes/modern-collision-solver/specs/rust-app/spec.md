# rust-app Specification (Delta: modern-collision-solver)

## ADDED Requirements

### Requirement: App Collision Solver Wiring, CLI Flags, Replay Guard, and Docs
`LiveGameSession` and `openkor` SHALL apply `OpenKorSettings.collision_solver` (overridable via `--collision-solver <modern|classic>` using `OpenKorCliShadow`) through a centralized effective-mode sync that forces `Classic` during `.tr` replay playback and recording, keep `openkor-headless` defaulting to `Classic` (with opt-in `--collision-solver` / `OPENKOR_COLLISION_SOLVER`), and record `DEV-049` in `docs/DEVIATIONS.md` plus `[PHYSICS]` in `AGENTS.md`.

#### Scenario: CLI override, mid-replay toggle, headless opt-in, and Oracle parity all hold
- **WHEN** `openkor` runs with `--collision-solver classic`, a user toggles `"Физика столкн."` while playing or recording a `.tr` replay and later exits replay, and `openkor-headless` runs both default (`Classic`) and `--collision-solver modern` scenarios
- **THEN** `--collision-solver` overrides runtime without altering `openkor.ini`, active `.tr` playback/recording stays locked to `Classic` and restores the user's choice afterward, default `openkor-headless` stays bit-exact for Oracle v2, and opt-in `Modern` headless runs exercise the modern solver cleanly.
