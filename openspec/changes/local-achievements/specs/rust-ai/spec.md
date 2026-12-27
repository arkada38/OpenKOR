# rust-ai Delta Specification

## ADDED Requirements

### Requirement: Zero-Side-Effect AI Achievement Signals
`crates/openkor-ai` SHALL define a pure-Rust `AiAchievementSignal` enum and a default no-op `AiHost::on_achievement_signal` callback emitting signals for cargo loads/damage/losses, competitor arrivals, deliveries, fine banners, trip aborts, cash updates, road-node passes, career ring-race wins, and Mafia bribes without perturbing deterministic simulation or `.pl1` state.

#### Scenario: Delivery, cargo damage, and sole Pentium loss emit exact signals
- **WHEN** a local human player loads cargo, takes partial cargo damage, loses a sole `PENTIUM_III` order, or delivers multiple orders with different remaining fractions
- **THEN** `AiHost::on_achievement_signal` receives `CargoLoaded` (with `at_start_money` and active order count), `CargoDamaged`, `OrderLost { is_pentium_iii: true }` (captured before order removal), and `Delivery` carrying total earnings and the minimum integer integrity percentage across all delivered orders.

#### Scenario: Node pass, ring-race win, traffic fines, trip aborts, and Mafia bribe emit signals
- **WHEN** a local human player passes a road node, finishes a career ring race (`scenario == 0`) in first place, receives a traffic-violation banner (`10/11/12/14/15/16`), expires/drops/loses illegal orders, or pays a Mafia protection bribe (`role == 6`, `flags & 8 != 0`)
- **THEN** `AiHost::on_achievement_signal` receives the corresponding typed signal with `safe_sqrt` distance to node `0` where applicable, while `NullAiHost` and deterministic Oracle simulation state remain bit-exact unchanged.
