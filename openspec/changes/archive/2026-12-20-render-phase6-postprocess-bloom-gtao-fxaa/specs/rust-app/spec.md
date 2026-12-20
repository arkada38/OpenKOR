## ADDED Requirements

### Requirement: Live Bloom, GTAO, and FXAA Wiring, CLI Overrides, and Prepass Sharing with Oracle Invariance
`LiveGameSession`, `LiveWorldRenderer`, and `openkor` SHALL parse tri-state `--bloom`, `--ao`, and `--fxaa` CLI flags (fail-closed on invalid tokens), sync `bloom`/`ao`/`fxaa` and `RenderDebugView::AmbientOcclusion` into `RenderEngine` live from `openkor.ini`/CLI/`SetOpenKorGraphics`, gate Desktop Prepass on `desktop_prepass_active()` (`SSR || AO`) and Pass 6 SSR on `desktop_ssr_active()`, and keep `openkor-oracle` bit-exact.

#### Scenario: Live session executes Bloom, GTAO (with and without SSR), and 1x FXAA while preserving Oracle invariance
- **WHEN** `LiveGameSession` launches with `--bloom on --ao on --fxaa on` (testing `High`/`Ultra` with shared Prepass+GTAO+SSR+Bloom, `Medium` reflections + `ao on` with Prepass+GTAO and zero SSR, `Low` with `msaa=1` + Bloom + FXAA, `RenderDebugView::AmbientOcclusion`, and `Classic` with all post-processing off) alongside an unrendered headless `LiveGameSession`
- **THEN** CLI validation accepts `on|off|1|0|true|false` and rejects invalid tokens with non-zero exit, `PassProfiler` reports `"Bloom"` when enabled, `"Prepass"` + `"GTAO"` whenever Desktop AO is active (omitting `"SSR"` when reflections `< High`), and `"FXAA"` when `msaa == 1 && fxaa == true`, `Classic` drops all post-processing passes cleanly, and every `oracle_frame_snapshot` matches headless stepping bit-for-bit
