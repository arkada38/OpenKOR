//! Vehicle engine control synchronization, hitch/unhitch lifecycle, and trailer taker search.

/// Return codes for [`find_taker`], preserving exact retail numeric contracts.
pub const TAKER_OK: i32 = 0;
pub const TAKER_ERR_NULL_VEHICLE: i32 = 1;
pub const TAKER_ERR_WRONG_KIND: i32 = 2;
pub const TAKER_ERR_NO_ENGINE: i32 = 3;
pub const TAKER_ERR_ALREADY_TOWED: i32 = 4;
pub const TAKER_ERR_NO_LIST: i32 = 8;
pub const TAKER_ERR_NO_CANDIDATE: i32 = 1;

/// Engine control and sync fields copied from a tractor to its towed vehicle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TowedSyncState {
    pub active: u8,
    pub ctrl12: i32,
    pub ctrl16: i32,
    pub gear20: i16,
    pub gear22: i16,
    pub aux24: i16,
    pub aux26: i16,
    pub flags92: i32,
    pub sync_20860: i32,
    pub sync_20916: i32,
}

/// Pure fields applied by [`unhitch_tractor`] prior to resetting the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TractorUnhitchFields {
    pub sync_detached: i32,
    pub cab_vec_bits: [u32; 3],
    pub cab_i10096: i32,
}

/// Pure fields applied by [`unhitch_trailer`] prior to resetting the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailerUnhitchPreFields {
    pub sync_detached: i32,
    pub cab_vec_bits: [u32; 3],
    pub cab_f10000: f32,
    pub cab_s10006: i16,
}

/// Pure fields applied by [`attach_vehicle`] prior to `Car_CountType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttachPreFields {
    pub sync_detached: i32,
    pub cab_vec_bits: [u32; 3],
    pub cab_i10096: i32,
    pub cab_i10100: i32,
}

/// Pure fields applied by [`attach_vehicle`] after `Car_CountType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttachPostFields {
    pub cab_i10000: i32,
    pub cab_s10006: i16,
    pub cab_s10008: i16,
    pub cab_s10010: i16,
    pub hitch_timer: i64,
}

/// Fine-grained host operations for vehicle hitch/unhitch transitions.
///
/// Using per-phase field writes rather than a monolithic struct writeback guarantees
/// that fields mutated by `Engine_4eec20` (`f10000`, `s10006`) or `Car_CountType`
/// are never clobbered.
pub trait HitchLifecycleHost {
    fn apply_tractor_unhitch(&mut self, fields: TractorUnhitchFields);
    fn apply_trailer_unhitch_pre(&mut self, fields: TrailerUnhitchPreFields);
    fn clear_towed_link(&mut self);
    fn apply_attach_pre(&mut self, fields: AttachPreFields);
    fn apply_attach_post(&mut self, fields: AttachPostFields);
    fn reset_engine(&mut self);
    fn count_type(&mut self);
    fn reset_switch(&mut self, index: i32);
}

/// Host callbacks for [`find_taker`], preserving exact validation and wakeup order.
pub trait TakerHost {
    fn has_vehicle(&self) -> bool;
    fn vehicle_kind(&mut self) -> i32;
    fn has_engine(&self) -> bool;
    fn has_towed(&self) -> bool;
    fn has_candidate_list(&self) -> bool;
    fn prepare_matrix(&mut self);
    fn next_candidate(&mut self) -> Option<usize>;
    fn candidate_kind(&mut self, handle: usize) -> i32;
    fn hitch_check(&mut self, handle: usize) -> i32;
    fn candidate_is_inactive(&self, handle: usize) -> bool;
    fn wake_candidate(&mut self, handle: usize);
    fn hitch_trailer(&mut self, handle: usize, arg: i32);
}

/// Computes the towed vehicle's synchronized engine state from the tractor.
///
/// When `hitch_nonzero` is `true` (`tractor.i21892 != 0` at full 64-bit width),
/// `gear22` and `ctrl16` are forced to `0`.
#[must_use]
pub const fn copy_to_towed(mut src: TowedSyncState, hitch_nonzero: bool) -> TowedSyncState {
    if hitch_nonzero {
        src.gear22 = 0;
        src.ctrl16 = 0;
    }
    src
}

/// Tractor-side unhitch transition (`Car_558930`).
///
/// Writes only tractor unhitch fields and invokes `reset_engine` with no post-write,
/// preserving any writes `Engine_4eec20` performs on `f10000`/`s10006`.
pub fn unhitch_tractor(host: &mut impl HitchLifecycleHost) {
    host.apply_tractor_unhitch(TractorUnhitchFields {
        sync_detached: 1,
        cab_vec_bits: [0, 0, 0],
        cab_i10096: 0,
    });
    host.reset_engine();
}

/// Trailer-side unhitch transition (`Car_55ed50`).
pub fn unhitch_trailer(host: &mut impl HitchLifecycleHost) {
    host.apply_trailer_unhitch_pre(TrailerUnhitchPreFields {
        sync_detached: 1,
        cab_vec_bits: [0, 0, 0],
        cab_f10000: 1.0,
        cab_s10006: 1,
    });
    host.reset_engine();
    host.clear_towed_link();
    host.reset_switch(0);
}

/// Vehicle hitch attachment transition (`Vehicle_Attach55ec70`).
pub fn attach_vehicle(host: &mut impl HitchLifecycleHost, attach_vec_bits: [u32; 3]) {
    host.apply_attach_pre(AttachPreFields {
        sync_detached: 0,
        cab_vec_bits: attach_vec_bits,
        cab_i10096: 1,
        cab_i10100: 0,
    });
    host.count_type();
    host.apply_attach_post(AttachPostFields {
        cab_i10000: 0,
        cab_s10006: 0,
        cab_s10008: 0,
        cab_s10010: 0,
        hitch_timer: 0,
    });
    host.reset_switch(0);
}

/// Searches for a compatible trailer candidate, wakes it if inactive, and hitches it.
///
/// Returns `0` on attach, or the retail rejection reason (`1`, `2`, `3`, `4`, `8`, or the
/// last candidate's non-zero `hitch_check` result).
pub fn find_taker(host: &mut impl TakerHost, arg: i32) -> i32 {
    if !host.has_vehicle() {
        return TAKER_ERR_NULL_VEHICLE;
    }
    if host.vehicle_kind() != 1 {
        return TAKER_ERR_WRONG_KIND;
    }
    if !host.has_engine() {
        return TAKER_ERR_NO_ENGINE;
    }
    if host.has_towed() {
        return TAKER_ERR_ALREADY_TOWED;
    }
    if !host.has_candidate_list() {
        return TAKER_ERR_NO_LIST;
    }
    host.prepare_matrix();
    let mut target: Option<usize> = None;
    let mut last_err = TAKER_ERR_NO_CANDIDATE;
    while let Some(candidate) = host.next_candidate() {
        if host.candidate_kind(candidate) == 2 {
            let reason = host.hitch_check(candidate);
            if reason == TAKER_OK {
                target = Some(candidate);
                break;
            }
            last_err = reason;
        }
    }
    let Some(target) = target else {
        return last_err;
    };
    if host.candidate_is_inactive(target) {
        host.wake_candidate(target);
    }
    host.hitch_trailer(target, arg);
    TAKER_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockLifecycleHost {
        log: Vec<&'static str>,
        last_attach_vec: [u32; 3],
        last_switch: i32,
        engine_mutated_f10000: f32,
    }

    impl MockLifecycleHost {
        fn new() -> Self {
            Self {
                log: Vec::new(),
                last_attach_vec: [0; 3],
                last_switch: -1,
                engine_mutated_f10000: 0.0,
            }
        }
    }

    impl HitchLifecycleHost for MockLifecycleHost {
        fn apply_tractor_unhitch(&mut self, fields: TractorUnhitchFields) {
            assert_eq!(fields.sync_detached, 1);
            assert_eq!(fields.cab_vec_bits, [0, 0, 0]);
            assert_eq!(fields.cab_i10096, 0);
            self.log.push("tractor_pre");
        }

        fn apply_trailer_unhitch_pre(&mut self, fields: TrailerUnhitchPreFields) {
            assert_eq!(fields.sync_detached, 1);
            assert_eq!(fields.cab_vec_bits, [0, 0, 0]);
            assert_eq!(fields.cab_f10000, 1.0);
            assert_eq!(fields.cab_s10006, 1);
            self.log.push("trailer_pre");
        }

        fn clear_towed_link(&mut self) {
            self.log.push("clear_towed");
        }

        fn apply_attach_pre(&mut self, fields: AttachPreFields) {
            assert_eq!(fields.sync_detached, 0);
            assert_eq!(fields.cab_i10096, 1);
            assert_eq!(fields.cab_i10100, 0);
            self.last_attach_vec = fields.cab_vec_bits;
            self.log.push("attach_pre");
        }

        fn apply_attach_post(&mut self, fields: AttachPostFields) {
            assert_eq!(fields.cab_i10000, 0);
            assert_eq!(fields.cab_s10006, 0);
            assert_eq!(fields.cab_s10008, 0);
            assert_eq!(fields.cab_s10010, 0);
            assert_eq!(fields.hitch_timer, 0);
            self.log.push("attach_post");
        }

        fn reset_engine(&mut self) {
            self.engine_mutated_f10000 = 1.0;
            self.log.push("reset_engine");
        }

        fn count_type(&mut self) {
            self.log.push("count_type");
        }

        fn reset_switch(&mut self, index: i32) {
            self.last_switch = index;
            self.log.push("reset_switch");
        }
    }

    struct MockCandidate {
        handle: usize,
        kind: i32,
        check_res: i32,
        inactive: bool,
    }

    struct MockTakerHost {
        has_vehicle: bool,
        vehicle_kind: i32,
        has_engine: bool,
        has_towed: bool,
        has_list: bool,
        candidates: Vec<MockCandidate>,
        cursor: usize,
        log: Vec<String>,
    }

    impl MockTakerHost {
        fn valid(candidates: Vec<MockCandidate>) -> Self {
            Self {
                has_vehicle: true,
                vehicle_kind: 1,
                has_engine: true,
                has_towed: false,
                has_list: true,
                candidates,
                cursor: 0,
                log: Vec::new(),
            }
        }
    }

    impl TakerHost for MockTakerHost {
        fn has_vehicle(&self) -> bool {
            self.has_vehicle
        }
        fn vehicle_kind(&mut self) -> i32 {
            self.log.push("vehicle_kind".to_string());
            self.vehicle_kind
        }
        fn has_engine(&self) -> bool {
            self.has_engine
        }
        fn has_towed(&self) -> bool {
            self.has_towed
        }
        fn has_candidate_list(&self) -> bool {
            self.has_list
        }
        fn prepare_matrix(&mut self) {
            self.log.push("prepare_matrix".to_string());
        }
        fn next_candidate(&mut self) -> Option<usize> {
            let cand = self.candidates.get(self.cursor)?;
            self.cursor += 1;
            Some(cand.handle)
        }
        fn candidate_kind(&mut self, handle: usize) -> i32 {
            self.candidates
                .iter()
                .find(|c| c.handle == handle)
                .map_or(0, |c| c.kind)
        }
        fn hitch_check(&mut self, handle: usize) -> i32 {
            self.log.push(format!("check:{handle}"));
            self.candidates
                .iter()
                .find(|c| c.handle == handle)
                .map_or(1, |c| c.check_res)
        }
        fn candidate_is_inactive(&self, handle: usize) -> bool {
            self.candidates
                .iter()
                .find(|c| c.handle == handle)
                .is_some_and(|c| c.inactive)
        }
        fn wake_candidate(&mut self, handle: usize) {
            self.log.push(format!("wake:{handle}"));
        }
        fn hitch_trailer(&mut self, handle: usize, arg: i32) {
            self.log.push(format!("hitch:{handle}:{arg}"));
        }
    }

    #[test]
    fn copy_to_towed_preserves_and_overrides_fields() {
        let src = TowedSyncState {
            active: 1,
            ctrl12: 11,
            ctrl16: 22,
            gear20: 3,
            gear22: 4,
            aux24: 5,
            aux26: 6,
            flags92: 0x55,
            sync_20860: 77,
            sync_20916: 88,
        };
        assert_eq!(copy_to_towed(src, false), src);

        let overridden = copy_to_towed(src, true);
        assert_eq!(overridden.gear22, 0);
        assert_eq!(overridden.ctrl16, 0);
        assert_eq!(overridden.gear20, 3);
        assert_eq!(overridden.ctrl12, 11);
        assert_eq!(overridden.active, 1);
        assert_eq!(overridden.flags92, 0x55);
        assert_eq!(overridden.sync_20860, 77);
        assert_eq!(overridden.sync_20916, 88);
    }

    #[test]
    fn lifecycle_transitions_preserve_exact_ordering() {
        let mut h = MockLifecycleHost::new();
        unhitch_tractor(&mut h);
        assert_eq!(h.log, vec!["tractor_pre", "reset_engine"]);
        assert_eq!(h.engine_mutated_f10000, 1.0);

        let mut h = MockLifecycleHost::new();
        unhitch_trailer(&mut h);
        assert_eq!(
            h.log,
            vec!["trailer_pre", "reset_engine", "clear_towed", "reset_switch"]
        );
        assert_eq!(h.last_switch, 0);

        let mut h = MockLifecycleHost::new();
        let vec_bits = [0x3f80_0000, 0x4000_0000, 0x4040_0000];
        attach_vehicle(&mut h, vec_bits);
        assert_eq!(
            h.log,
            vec!["attach_pre", "count_type", "attach_post", "reset_switch"]
        );
        assert_eq!(h.last_attach_vec, vec_bits);
        assert_eq!(h.last_switch, 0);
    }

    #[test]
    fn find_taker_preconditions_scan_and_wakeup() {
        let mut h = MockTakerHost::valid(vec![]);
        h.has_vehicle = false;
        assert_eq!(find_taker(&mut h, 9), TAKER_ERR_NULL_VEHICLE);
        assert!(h.log.is_empty(), "must not vcall null vehicle");

        let mut h = MockTakerHost::valid(vec![]);
        h.vehicle_kind = 3;
        assert_eq!(find_taker(&mut h, 9), TAKER_ERR_WRONG_KIND);

        let mut h = MockTakerHost::valid(vec![]);
        h.has_engine = false;
        assert_eq!(find_taker(&mut h, 9), TAKER_ERR_NO_ENGINE);

        let mut h = MockTakerHost::valid(vec![]);
        h.has_towed = true;
        assert_eq!(find_taker(&mut h, 9), TAKER_ERR_ALREADY_TOWED);

        let mut h = MockTakerHost::valid(vec![]);
        h.has_list = false;
        assert_eq!(find_taker(&mut h, 9), TAKER_ERR_NO_LIST);

        // Non-null list with no kind==2 candidates returns 1 (initial `r = 1`), after matrix prep.
        let mut h = MockTakerHost::valid(vec![MockCandidate {
            handle: 10,
            kind: 1,
            check_res: 0,
            inactive: false,
        }]);
        assert_eq!(find_taker(&mut h, 9), TAKER_ERR_NO_CANDIDATE);
        assert_eq!(h.log, vec!["vehicle_kind", "prepare_matrix"]);

        // Multiple failed kind==2 candidates return the LAST non-zero check code.
        let mut h = MockTakerHost::valid(vec![
            MockCandidate {
                handle: 10,
                kind: 2,
                check_res: 5,
                inactive: false,
            },
            MockCandidate {
                handle: 20,
                kind: 2,
                check_res: 7,
                inactive: false,
            },
        ]);
        assert_eq!(find_taker(&mut h, 9), 7);

        // First matching candidate stops scan, wakes if inactive, then hitches with `arg`.
        let mut h = MockTakerHost::valid(vec![
            MockCandidate {
                handle: 10,
                kind: 2,
                check_res: 6,
                inactive: false,
            },
            MockCandidate {
                handle: 20,
                kind: 2,
                check_res: 0,
                inactive: true,
            },
            MockCandidate {
                handle: 30,
                kind: 2,
                check_res: 0,
                inactive: false,
            },
        ]);
        assert_eq!(find_taker(&mut h, 42), TAKER_OK);
        assert_eq!(
            h.log,
            vec![
                "vehicle_kind",
                "prepare_matrix",
                "check:10",
                "check:20",
                "wake:20",
                "hitch:20:42"
            ]
        );
    }
}
