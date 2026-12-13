//! Strongly typed, deterministically ordered domain handles for `openkor-ai`.
//!
//! All handles wrap `u32` and implement `Ord` so they can be used as deterministic
//! keys in `BTreeMap`/`BTreeSet`. Conversion to/from retail `i32` (`-1` sentinel)
//! fails closed for values exceeding `i32::MAX as u32` so no valid handle can wrap
//! into a negative sentinel.

use core::fmt;

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident, $label:literal) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(u32);

        impl $name {
            /// Constructs a typed handle from a non-negative `u32` identifier.
            #[must_use]
            #[inline]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            /// Returns the underlying `u32` identifier.
            #[must_use]
            #[inline]
            pub const fn raw(self) -> u32 {
                self.0
            }

            /// Returns the identifier widened to `usize` for slice/table indexing.
            #[must_use]
            #[inline]
            pub const fn index(self) -> usize {
                self.0 as usize
            }

            /// Converts a retail `i32` identifier (`< 0` sentinel → `None`).
            #[must_use]
            #[inline]
            pub const fn from_raw(raw: i32) -> Option<Self> {
                if raw >= 0 {
                    Some(Self(raw as u32))
                } else {
                    None
                }
            }

            /// Converts an optional handle to a retail `i32` (`None` → `-1`).
            ///
            /// Returns `None` if the handle exceeds `i32::MAX as u32` so it can
            /// never wrap into a negative sentinel.
            #[must_use]
            #[inline]
            pub const fn try_to_raw(id: Option<Self>) -> Option<i32> {
                match id {
                    None => Some(-1),
                    Some(v) if v.0 <= i32::MAX as u32 => Some(v.0 as i32),
                    Some(_) => None,
                }
            }

            /// Fail-closed conversion to a retail `i32` (`None` → `-1`).
            ///
            /// # Panics
            /// Panics if `id` is `Some(v)` with `v.raw() > i32::MAX as u32`.
            #[must_use]
            #[inline]
            pub const fn to_raw(id: Option<Self>) -> i32 {
                match Self::try_to_raw(id) {
                    Some(v) => v,
                    None => panic!(concat!($label, " exceeds i32::MAX")),
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", $label, self.0)
            }
        }
    };
}

define_id!(
    /// Identifier of an AI or human driver/player entity.
    PlayerId,
    "PlayerId"
);
define_id!(
    /// Identifier of a town/warehouse entry in the AI world table.
    TownId,
    "TownId"
);
define_id!(
    /// Identifier of a cargo order slot or template entry.
    OrderId,
    "OrderId"
);
define_id!(
    /// Identifier of a vehicle descriptor or live vehicle handle.
    VehicleId,
    "VehicleId"
);
define_id!(
    /// Identifier of a world cluster room.
    RoomId,
    "RoomId"
);
define_id!(
    /// Identifier of a merchandise/cargo type in the commodity table.
    CargoId,
    "CargoId"
);

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    macro_rules! test_handle_roundtrip {
        ($ty:ty) => {{
            assert_eq!(<$ty>::from_raw(-1), None);
            assert_eq!(<$ty>::from_raw(i32::MIN), None);
            assert_eq!(<$ty>::try_to_raw(None), Some(-1));
            assert_eq!(<$ty>::to_raw(None), -1);

            for raw in [0i32, 1, 42, i32::MAX] {
                let h = <$ty>::from_raw(raw).expect("non-negative raw id");
                assert_eq!(h.raw(), raw as u32);
                assert_eq!(h.index(), raw as usize);
                assert_eq!(<$ty>::try_to_raw(Some(h)), Some(raw));
                assert_eq!(<$ty>::to_raw(Some(h)), raw);
            }

            let over_min = <$ty>::new((i32::MAX as u32) + 1);
            let over_max = <$ty>::new(u32::MAX);
            assert_eq!(<$ty>::try_to_raw(Some(over_min)), None);
            assert_eq!(<$ty>::try_to_raw(Some(over_max)), None);
        }};
    }

    #[test]
    fn all_handles_roundtrip_and_reject_overflow() {
        test_handle_roundtrip!(PlayerId);
        test_handle_roundtrip!(TownId);
        test_handle_roundtrip!(OrderId);
        test_handle_roundtrip!(VehicleId);
        test_handle_roundtrip!(RoomId);
        test_handle_roundtrip!(CargoId);
    }

    #[test]
    #[should_panic(expected = "PlayerId exceeds i32::MAX")]
    fn to_raw_panics_on_u32_max_sentinel_collision() {
        let _ = PlayerId::to_raw(Some(PlayerId::new(u32::MAX)));
    }

    #[test]
    #[should_panic(expected = "TownId exceeds i32::MAX")]
    fn to_raw_panics_just_above_i32_max() {
        let _ = TownId::to_raw(Some(TownId::new((i32::MAX as u32) + 1)));
    }

    #[test]
    fn handles_order_deterministically_in_btree_collections() {
        let mut set = BTreeSet::new();
        for raw in [5u32, 0, 12, 3, 5] {
            set.insert(TownId::new(raw));
        }
        let ordered: Vec<u32> = set.into_iter().map(TownId::raw).collect();
        assert_eq!(ordered, vec![0, 3, 5, 12]);

        let mut map = BTreeMap::new();
        map.insert(PlayerId::new(9), "nine");
        map.insert(PlayerId::new(2), "two");
        map.insert(PlayerId::new(4), "four");
        let pairs: Vec<(u32, &str)> = map.into_iter().map(|(k, v)| (k.raw(), v)).collect();
        assert_eq!(pairs, vec![(2, "two"), (4, "four"), (9, "nine")]);
        assert_eq!(format!("{}", CargoId::new(7)), "CargoId(7)");
    }
}
