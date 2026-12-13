//! Deterministic AI periodic and one-shot task scheduler (`Tasks_RunDue`,
//! `Task_RunAndReschedule`, `Ai_RescheduleLoadTask`).

use std::collections::VecDeque;

use openkor_road::SubtractiveRng;

use crate::ids::PlayerId;
use crate::{le_or_unordered, lt_or_unordered};

/// Catch-up multiplier (`g_64b698` = 8.0) matching `Tasks_RunDue`.
const CATCHUP_PERIOD_MULT: f64 = 8.0;

/// Fraction subtracted when forcing the load task due (`g_64b5a0` = 0.01).
const LOAD_TASK_PREEMPT_FRACTION: f64 = 0.01;

/// Exact retail period for `updateGhosts` (`pow(15.0, 1.0 - traffic_scale * 0.7) * 2.66666666666`).
#[must_use]
pub fn update_ghosts_period(traffic_scale: f64) -> f64 {
    15.0_f64.powf(1.0 - traffic_scale * 0.7) * 2.666_666_666_66
}

/// Retail task kind covering all 20 periodic world tasks and dynamic one-shot tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind {
    FormOrders,
    UpdateRating,
    UpdatePresents,
    UpdateGhosts,
    UpdateDealers,
    ObstaclesTask,
    UpdateAmbushes,
    ProvideRacesRegular,
    ProvideCompetitionRegular,
    UpdateCompanies,
    ExpirePlayerOrders,
    ExpirePresentOrders,
    DestroyStraySemitrailers,
    ExpireParkedCars,
    UpdateChasedCars,
    MarkAmbushes,
    DetectJams,
    RecoverServices,
    ChangeLanes,
    DamageCargo,
    PickPresent { player: PlayerId, present_id: u32 },
    Bankrupt { player: PlayerId },
    Bribe { player: PlayerId },
    Forfeit { amount_bits: u64 },
}

impl TaskKind {
    /// Creates a one-shot [`TaskKind::Forfeit`] carrying `amount` losslessly as IEEE-754 bits.
    #[must_use]
    pub const fn forfeit(amount: f64) -> Self {
        Self::Forfeit {
            amount_bits: amount.to_bits(),
        }
    }

    /// Returns the forfeit `f64` sum when `self` is [`TaskKind::Forfeit`].
    #[must_use]
    pub const fn forfeit_amount(self) -> Option<f64> {
        match self {
            Self::Forfeit { amount_bits } => Some(f64::from_bits(amount_bits)),
            _ => None,
        }
    }
    /// Retail trace/debug name of the task.
    #[must_use]
    pub const fn trace_name(self) -> &'static str {
        match self {
            Self::FormOrders => "formOrders",
            Self::UpdateRating => "updateRating",
            Self::UpdatePresents => "updatePresents",
            Self::UpdateGhosts => "updateGhosts",
            Self::UpdateDealers => "updateDealers",
            Self::ObstaclesTask => "ObstaclesTask",
            Self::UpdateAmbushes => "updateAmbushes",
            Self::ProvideRacesRegular => "provideRacesRegular",
            Self::ProvideCompetitionRegular => "provideCompetitionRegular",
            Self::UpdateCompanies => "updateCompanies",
            Self::ExpirePlayerOrders => "expirePlayerOrders",
            Self::ExpirePresentOrders => "expirePresentOrders",
            Self::DestroyStraySemitrailers => "destroyStraySemitrailers",
            Self::ExpireParkedCars => "expireParkedCars",
            Self::UpdateChasedCars => "updateChasedCars",
            Self::MarkAmbushes => "markAmbushes",
            Self::DetectJams => "detectJams",
            Self::RecoverServices => "recoverServices",
            Self::ChangeLanes => "changeLanes",
            Self::DamageCargo => "damageCargo",
            Self::PickPresent { .. } => "pickPresent",
            Self::Bankrupt { .. } => "bankrupt",
            Self::Bribe { .. } => "bribe",
            Self::Forfeit { .. } => "forfeit",
        }
    }
}

/// Single queued entry in [`TaskScheduler`] (`AiTask64`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScheduledTask {
    pub kind: TaskKind,
    pub due: f64,
    pub period: f64,
    pub one_shot: bool,
}

impl ScheduledTask {
    /// Creates a periodic task scheduled at `due` with interval `period`.
    #[must_use]
    pub const fn periodic(kind: TaskKind, due: f64, period: f64) -> Self {
        Self {
            kind,
            due,
            period,
            one_shot: false,
        }
    }

    /// Creates a one-shot task scheduled at `due` (`flags |= 1`).
    #[must_use]
    pub const fn one_shot(kind: TaskKind, due: f64) -> Self {
        Self {
            kind,
            due,
            period: 0.0,
            one_shot: true,
        }
    }
}

/// FIFO task queue with `active` gate matching retail `AiTaskScheduler` (`g_68b99c`).
#[derive(Debug, Clone, PartialEq)]
pub struct TaskScheduler {
    pub active: bool,
    pub tasks: VecDeque<ScheduledTask>,
}

impl Default for TaskScheduler {
    fn default() -> Self {
        Self {
            active: true,
            tasks: VecDeque::new(),
        }
    }
}

impl TaskScheduler {
    /// Creates an active empty scheduler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all queued tasks (`Ai_StartGame` reset).
    pub fn clear(&mut self) {
        self.tasks.clear();
    }

    /// Appends a task at the tail of the queue (`Task_Add`, `Forfeit`, `Bankrupt`, `Bribe`).
    pub fn push(&mut self, task: ScheduledTask) {
        self.tasks.push_back(task);
    }

    /// Prepends a task at the head of the queue (retail inserts only `PickPresent` at front).
    pub fn push_front(&mut self, task: ScheduledTask) {
        self.tasks.push_front(task);
    }

    /// Registers all 20 retail periodic tasks for scenario 0 in exact `Ai_StartGame` order.
    ///
    /// Draws once from `world_rng` to compute `ObstaclesTask`'s initial period (`600..=899`),
    /// setting its `due` to `obstacle_next_time`.
    pub fn register_default_tasks(
        &mut self,
        now: f64,
        traffic_scale: f64,
        obstacle_next_time: f64,
        world_rng: &mut SubtractiveRng,
    ) {
        self.clear();
        self.push(ScheduledTask::periodic(TaskKind::FormOrders, now, 10.0));
        self.push(ScheduledTask::periodic(TaskKind::UpdateRating, now, 8.0));
        self.push(ScheduledTask::periodic(TaskKind::UpdatePresents, now, 7.0));
        self.push(ScheduledTask::periodic(
            TaskKind::UpdateGhosts,
            now,
            update_ghosts_period(traffic_scale),
        ));
        self.push(ScheduledTask::periodic(TaskKind::UpdateDealers, now, 27.0));
        let obstacle_period = f64::from(world_rng.next_mod(300).unwrap_or(0) + 600);
        self.push(ScheduledTask::periodic(
            TaskKind::ObstaclesTask,
            obstacle_next_time,
            obstacle_period,
        ));
        self.push(ScheduledTask::periodic(TaskKind::UpdateAmbushes, now, 1.0));
        self.push(ScheduledTask::periodic(
            TaskKind::ProvideRacesRegular,
            now,
            29.5,
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::ProvideCompetitionRegular,
            now,
            29.5,
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::UpdateCompanies,
            now,
            29.5,
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::ExpirePlayerOrders,
            now,
            1.0,
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::ExpirePresentOrders,
            now,
            1.0,
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::DestroyStraySemitrailers,
            now,
            10.0,
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::ExpireParkedCars,
            now,
            19.0,
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::UpdateChasedCars,
            now,
            3.0,
        ));
        self.push(ScheduledTask::periodic(TaskKind::MarkAmbushes, now, 300.0));
        self.push(ScheduledTask::periodic(
            TaskKind::DetectJams,
            now,
            f64::from_bits(0x4022_6666_6666_6666), // 9.2
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::RecoverServices,
            now,
            f64::from_bits(0x403a_9999_9999_999a), // 26.6
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::ChangeLanes,
            now,
            f64::from_bits(0x401d_3333_3333_3333), // 7.3
        ));
        self.push(ScheduledTask::periodic(
            TaskKind::DamageCargo,
            now,
            f64::from_bits(0x4014_6666_6666_6666), // 5.1
        ));
    }

    /// Removes and returns the first queued task whose `due` is strictly before `clock()`,
    /// or `None` when `!self.active` or no task is due yet.
    pub fn pop_next_due<C>(&mut self, mut clock: C) -> Option<ScheduledTask>
    where
        C: FnMut() -> f64,
    {
        if !self.active {
            return None;
        }
        let idx = self.tasks.iter().position(|t| clock() > t.due)?;
        self.tasks.remove(idx)
    }

    /// Finalizes a task previously popped by [`Self::pop_next_due`] after its callback has run:
    /// reschedules `ObstaclesTask` via `world_rng`, applies the `8.0 * period` catch-up reset,
    /// clears `self.active`, and requeues periodic tasks at the tail.
    pub fn finish_due_task<C>(
        &mut self,
        mut task: ScheduledTask,
        mut clock: C,
        world_rng: &mut SubtractiveRng,
        obstacle_next_time: &mut f64,
    ) where
        C: FnMut() -> f64,
    {
        if task.kind == TaskKind::ObstaclesTask {
            task.period = f64::from(world_rng.next_mod(300).unwrap_or(0) + 600);
            *obstacle_next_time = task.due;
        }
        task.due += task.period;
        let check_now = clock();
        if lt_or_unordered(task.period * CATCHUP_PERIOD_MULT + task.due, check_now) {
            task.due = clock() + task.period;
        }
        self.active = false;
        if !task.one_shot {
            self.tasks.push_back(task);
        }
    }

    /// Executes at most one due task (`Tasks_RunDue`), returning its [`TaskKind`] if one ran.
    ///
    /// Retail parity:
    /// - Returns `None` immediately when `!self.active`.
    /// - Selects the first queued task satisfying `now > task.due` (strict IEEE-754 `>`).
    /// - Runs `callback(kind)`; for [`TaskKind::ObstaclesTask`], draws `(world_rng.next() % 300 + 600) as f64`
    ///   as the new `period` and snapshots the pre-addition `due` into `*obstacle_next_time` (`Task_RunAndReschedule`).
    /// - Advances `due = period + due`; if `lt_or_unordered(period * 8.0 + due, post_now)`, resets
    ///   `due = post_now + period`.
    /// - Clears `self.active = false` and requeues periodic tasks at the tail or drops one-shot tasks.
    pub fn run_next_due<F, C>(
        &mut self,
        mut clock: C,
        world_rng: &mut SubtractiveRng,
        obstacle_next_time: &mut f64,
        callback: F,
    ) -> Option<TaskKind>
    where
        C: FnMut() -> f64,
        F: FnOnce(TaskKind),
    {
        let task = self.pop_next_due(&mut clock)?;
        let kind = task.kind;
        callback(kind);
        self.finish_due_task(task, clock, world_rng, obstacle_next_time);
        Some(kind)
    }

    /// Moves `ProvideCompetitionRegular` to the front of the queue and sets
    /// `due = now - period * 0.01` only when `!(now > due)` (`Ai_RescheduleLoadTask`).
    ///
    /// Returns `true` if `ProvideCompetitionRegular` was present in the queue.
    pub fn reschedule_load_task(&mut self, now: f64) -> bool {
        let Some(pos) = self
            .tasks
            .iter()
            .position(|t| t.kind == TaskKind::ProvideCompetitionRegular)
        else {
            return false;
        };
        if let Some(mut task) = self.tasks.remove(pos) {
            if le_or_unordered(now, task.due) {
                task.due = now - task.period * LOAD_TASK_PREEMPT_FRACTION;
            }
            self.tasks.push_front(task);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_scheduler_runs_nothing_and_strict_gt_gates_due() {
        let mut sched = TaskScheduler::new();
        sched.push(ScheduledTask::periodic(TaskKind::FormOrders, 10.0, 10.0));
        let mut rng = SubtractiveRng::init_default();
        let mut obs_time = 0.0;

        // Equal clock (10.0 > 10.0 is false) does not fire.
        let mut ran = Vec::new();
        assert_eq!(
            sched.run_next_due(|| 10.0, &mut rng, &mut obs_time, |k| ran.push(k)),
            None
        );
        assert!(ran.is_empty());
        assert!(sched.active);

        // Inactive gate skips even when overdue.
        sched.active = false;
        assert_eq!(
            sched.run_next_due(|| 50.0, &mut rng, &mut obs_time, |k| ran.push(k)),
            None
        );
        assert!(ran.is_empty());

        // Active and strictly greater executes once, clears active, requeues at tail.
        sched.active = true;
        sched.push(ScheduledTask::periodic(TaskKind::UpdateRating, 5.0, 8.0));
        assert_eq!(
            sched.run_next_due(|| 10.5, &mut rng, &mut obs_time, |k| ran.push(k)),
            Some(TaskKind::FormOrders)
        );
        assert!(!sched.active);
        assert_eq!(ran, vec![TaskKind::FormOrders]);
        assert_eq!(sched.tasks.len(), 2);
        assert_eq!(sched.tasks[0].kind, TaskKind::UpdateRating);
        assert_eq!(sched.tasks[1].kind, TaskKind::FormOrders);
        assert_eq!(sched.tasks[1].due, 20.0);
    }

    #[test]
    fn one_shot_deletion_and_catch_up_reset() {
        let mut sched = TaskScheduler::new();
        sched.push(ScheduledTask::one_shot(
            TaskKind::Bankrupt {
                player: PlayerId::new(4),
            },
            1.0,
        ));
        sched.push(ScheduledTask::periodic(TaskKind::UpdateAmbushes, 1.0, 1.0));
        let mut rng = SubtractiveRng::init_default();
        let mut obs_time = 0.0;

        // First due task is one-shot -> deleted after running.
        let fired = sched.run_next_due(|| 2.0, &mut rng, &mut obs_time, |_| {});
        assert_eq!(
            fired,
            Some(TaskKind::Bankrupt {
                player: PlayerId::new(4)
            })
        );
        assert_eq!(sched.tasks.len(), 1);

        // Behind schedule: due=1.0, period=1.0 -> due+period=2.0, 2.0 + 8*1.0 = 10.0 < 15.0 -> reset to 15.0 + 1.0.
        sched.active = true;
        let fired = sched.run_next_due(|| 15.0, &mut rng, &mut obs_time, |_| {});
        assert_eq!(fired, Some(TaskKind::UpdateAmbushes));
        assert_eq!(sched.tasks[0].due, 16.0);
    }

    #[test]
    fn obstacles_task_draws_period_and_snapshots_prior_due() {
        let mut rng = SubtractiveRng::init_default();
        let mut expected_rng = SubtractiveRng::init_default();
        let expected_period = f64::from(expected_rng.next_mod(300).unwrap_or(0) + 600);

        let mut sched = TaskScheduler::new();
        sched.push(ScheduledTask::periodic(
            TaskKind::ObstaclesTask,
            600.0,
            650.0,
        ));
        let mut obs_time = -1.0;

        let fired = sched.run_next_due(|| 601.0, &mut rng, &mut obs_time, |_| {});
        assert_eq!(fired, Some(TaskKind::ObstaclesTask));
        // Retail Task_RunAndReschedule snapshots pre-addition due into obstacle_next_time.
        assert_eq!(obs_time, 600.0);
        assert_eq!(sched.tasks[0].period, expected_period);
        assert_eq!(sched.tasks[0].due, 600.0 + expected_period);
    }

    #[test]
    fn reschedule_load_task_moves_front_and_guards_overdue() {
        let mut sched = TaskScheduler::new();
        let mut rng = SubtractiveRng::init_default();
        sched.register_default_tasks(100.0, 1.0, 700.0, &mut rng);
        assert_eq!(sched.tasks.len(), 20);
        assert_eq!(sched.tasks[5].kind, TaskKind::ObstaclesTask);
        assert_eq!(sched.tasks[5].due, 700.0);

        // When not yet overdue (100.0 > 100.0 is false), due shifts to 100.0 - 29.5 * 0.01.
        assert!(sched.reschedule_load_task(100.0));
        assert_eq!(sched.tasks[0].kind, TaskKind::ProvideCompetitionRegular);
        assert!((sched.tasks[0].due - (100.0 - 29.5 * 0.01)).abs() < 1e-12);

        // When already overdue (100.0 > 99.705), due is left untouched.
        let prev_due = sched.tasks[0].due;
        assert!(sched.reschedule_load_task(100.0));
        assert_eq!(sched.tasks[0].due, prev_due);
    }

    #[test]
    fn default_tasks_match_retail_ghost_period_and_exact_bits() {
        let mut sched = TaskScheduler::new();
        let mut rng = SubtractiveRng::init_default();
        sched.register_default_tasks(50.0, 0.5, 650.0, &mut rng);
        assert_eq!(sched.tasks.len(), 20);
        let ghosts = sched
            .tasks
            .iter()
            .find(|t| t.kind == TaskKind::UpdateGhosts)
            .expect("updateGhosts");
        let expected = 15.0_f64.powf(1.0 - 0.5 * 0.7) * 2.666_666_666_66;
        assert_eq!(ghosts.period.to_bits(), expected.to_bits());
        assert_eq!(sched.tasks[16].period.to_bits(), 0x4022_6666_6666_6666);
        assert_eq!(sched.tasks[17].period.to_bits(), 0x403a_9999_9999_999a);
        assert_eq!(sched.tasks[18].period.to_bits(), 0x401d_3333_3333_3333);
        assert_eq!(sched.tasks[19].period.to_bits(), 0x4014_6666_6666_6666);
    }

    #[test]
    fn push_front_and_forfeit_payload_preserve_order_and_bits() {
        let mut sched = TaskScheduler::new();
        let forfeit = TaskKind::forfeit(12_345.75);
        assert_eq!(forfeit.forfeit_amount(), Some(12_345.75));
        assert_eq!(TaskKind::FormOrders.forfeit_amount(), None);

        sched.push(ScheduledTask::one_shot(forfeit, 18.0));
        sched.push_front(ScheduledTask::one_shot(
            TaskKind::PickPresent {
                player: PlayerId::new(2),
                present_id: 9,
            },
            10.0,
        ));
        assert_eq!(
            sched.tasks[0].kind,
            TaskKind::PickPresent {
                player: PlayerId::new(2),
                present_id: 9
            }
        );
        assert_eq!(sched.tasks[1].kind, forfeit);
    }
}
