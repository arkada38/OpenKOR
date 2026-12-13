//! Strongly typed deterministic handles for `openkor-world`.

/// Base object ID assigned to slot 0 of the 300-slot moving-object ID pool.
pub const OBJECT_ID_BASE: i32 = 100;

/// Number of reusable slots in the moving-object ID pool (`[100..400)`).
pub const OBJECT_ID_SLOTS: usize = 300;

/// Number of weather presets (`WEATHER1..WEATHER8`) in `WEATHER.INI`.
pub const WEATHER_PRESET_COUNT: usize = 8;

/// Strongly typed moving-object identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId(i32);

impl ObjectId {
    /// Creates an [`ObjectId`] if `raw` lies inside the pooled `[100..400)` range.
    #[must_use]
    pub const fn from_pooled(raw: i32) -> Option<Self> {
        if raw >= OBJECT_ID_BASE && raw < OBJECT_ID_BASE + OBJECT_ID_SLOTS as i32 {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Creates an [`ObjectId`] from any raw `i32` (including overflow IDs `>= 400`).
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw integer ID.
    #[must_use]
    pub const fn raw(self) -> i32 {
        self.0
    }

    /// Returns the 0-based pool slot index if this ID lies in `[100..400)`.
    #[must_use]
    pub const fn pool_slot(self) -> Option<usize> {
        let off = self.0.wrapping_sub(OBJECT_ID_BASE) as u32;
        if (off as usize) < OBJECT_ID_SLOTS {
            Some(off as usize)
        } else {
            None
        }
    }
}

/// Strongly typed weather preset index (`0..8`, corresponding to `WEATHER1..WEATHER8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct WeatherZoneId(u8);

impl WeatherZoneId {
    /// Creates a [`WeatherZoneId`] if `raw` is in `0..8`.
    #[must_use]
    pub const fn new(raw: u8) -> Option<Self> {
        if (raw as usize) < WEATHER_PRESET_COUNT {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Converts a raw `u32` zone index, returning `None` if `>= 8`.
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        if (raw as usize) < WEATHER_PRESET_COUNT {
            Some(Self(raw as u8))
        } else {
            None
        }
    }

    /// Returns the 0-based preset index (`0..8`).
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the 1-based `WEATHER<N>` INI section number (`1..=8`).
    #[must_use]
    pub const fn ini_number(self) -> u8 {
        self.0 + 1
    }
}

/// Strongly typed static car/object model descriptor handle (index into `CarModelCatalog`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ModelId(i32);

impl ModelId {
    /// Creates a [`ModelId`] for any non-negative catalog index.
    #[must_use]
    pub const fn from_catalog(raw: i32) -> Option<Self> {
        if raw >= 0 { Some(Self(raw)) } else { None }
    }

    /// Creates a [`ModelId`] from any raw `i32`.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw model index.
    #[must_use]
    pub const fn raw(self) -> i32 {
        self.0
    }

    /// Returns the `usize` catalog index if non-negative.
    #[must_use]
    pub const fn catalog_index(self) -> Option<usize> {
        if self.0 >= 0 {
            Some(self.0 as usize)
        } else {
            None
        }
    }
}

/// Strongly typed deterministic moving-body / vehicle identifier (Wave-3 handle seam).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BodyId(i32);

impl BodyId {
    /// Creates a [`BodyId`] from a raw `i32`.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw body identifier.
    #[must_use]
    pub const fn raw(self) -> i32 {
        self.0
    }
}

/// Strongly typed deterministic moving-item scene identifier (Wave-3 handle seam).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ItemId(i32);

impl ItemId {
    /// Creates an [`ItemId`] from a raw `i32`.
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw item identifier.
    #[must_use]
    pub const fn raw(self) -> i32 {
        self.0
    }
}

impl From<ObjectId> for ItemId {
    #[inline]
    fn from(id: ObjectId) -> Self {
        Self(id.raw())
    }
}

/// Generational deterministic handle identifying a live entity owned by
/// [`crate::fleet::MoverFleet`].
///
/// A `generation` of `0` is reserved as an invalid/null sentinel so packed `u64`
/// encodings (`(u64::from(generation) << 32) | u64::from(index)`) are always
/// non-zero for valid handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MoverId {
    index: u32,
    generation: u32,
}

impl MoverId {
    /// Creates a [`MoverId`] if `generation != 0`.
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Option<Self> {
        if generation == 0 {
            None
        } else {
            Some(Self { index, generation })
        }
    }

    #[must_use]
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[must_use]
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    #[must_use]
    #[inline]
    pub const fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    #[must_use]
    #[inline]
    pub const fn from_u64(raw: u64) -> Option<Self> {
        let generation = (raw >> 32) as u32;
        let index = raw as u32;
        Self::new(index, generation)
    }
}

/// Generational deterministic handle identifying a live vehicle cab
/// (`TruckCarCab`) owned by [`crate::cab::CabFleet`].
///
/// A `generation` of `0` is reserved as an invalid/null sentinel so packed `u64`
/// encodings (`(u64::from(generation) << 32) | u64::from(index)`) are always
/// non-zero for valid handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CabId {
    index: u32,
    generation: u32,
}

impl CabId {
    /// Creates a [`CabId`] if `generation != 0`.
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Option<Self> {
        if generation == 0 {
            None
        } else {
            Some(Self { index, generation })
        }
    }

    #[must_use]
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[must_use]
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    #[must_use]
    #[inline]
    pub const fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    #[must_use]
    #[inline]
    pub const fn from_u64(raw: u64) -> Option<Self> {
        let generation = (raw >> 32) as u32;
        let index = raw as u32;
        Self::new(index, generation)
    }
}

/// Generational deterministic handle identifying a live vehicle (`TruckCar`)
/// owned by [`crate::vehicle::VehicleFleet`].
///
/// A `generation` of `0` is reserved as an invalid/null sentinel so packed `u64`
/// encodings (`(u64::from(generation) << 32) | u64::from(index)`) are always
/// non-zero for valid handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TruckCarId {
    index: u32,
    generation: u32,
}

impl TruckCarId {
    /// Creates a [`TruckCarId`] if `generation != 0`.
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Option<Self> {
        if generation == 0 {
            None
        } else {
            Some(Self { index, generation })
        }
    }

    #[must_use]
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[must_use]
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    #[must_use]
    #[inline]
    pub const fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    #[must_use]
    #[inline]
    pub const fn from_u64(raw: u64) -> Option<Self> {
        let generation = (raw >> 32) as u32;
        let index = raw as u32;
        Self::new(index, generation)
    }
}

/// Canonical pure-Rust surface query geometry & material POD (Wave-3 seam for
/// `SceQuery208` / `WorldQuery` without raw pointers or `usize` layout assumptions).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SurfaceQueryHit {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub start_pos: [f32; 3],
    pub dir: [f32; 3],
    pub has_material: bool,
    pub surface_kind: i32,
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn object_id_range_and_ordering() {
        assert_eq!(ObjectId::from_pooled(99), None);
        assert_eq!(ObjectId::from_pooled(400), None);
        assert_eq!(ObjectId::from_pooled(-1), None);
        assert_eq!(
            ObjectId::from_pooled(100).and_then(ObjectId::pool_slot),
            Some(0)
        );
        assert_eq!(
            ObjectId::from_pooled(399).and_then(ObjectId::pool_slot),
            Some(299)
        );

        let overflow = ObjectId::from_raw(400);
        assert_eq!(overflow.raw(), 400);
        assert_eq!(overflow.pool_slot(), None);

        let mut set = BTreeSet::new();
        set.insert(ObjectId::from_raw(200));
        set.insert(ObjectId::from_raw(100));
        set.insert(ObjectId::from_raw(150));
        let ordered: Vec<i32> = set.into_iter().map(ObjectId::raw).collect();
        assert_eq!(ordered, vec![100, 150, 200]);
    }

    #[test]
    fn weather_zone_id_range_and_ini_number() {
        assert_eq!(WeatherZoneId::new(8), None);
        assert_eq!(WeatherZoneId::from_u32(u32::MAX), None);
        for i in 0u8..8 {
            let z = WeatherZoneId::new(i).expect("valid weather zone");
            assert_eq!(z.index(), i as usize);
            assert_eq!(z.ini_number(), i + 1);
            assert_eq!(WeatherZoneId::from_u32(u32::from(i)), Some(z));
        }
    }

    #[test]
    fn wave3_handles_and_surface_query_hit() {
        assert_eq!(ModelId::from_catalog(-1), None);
        let m0 = ModelId::from_catalog(0).expect("valid model 0");
        let m34 = ModelId::from_catalog(34).expect("valid model 34");
        let m35 = ModelId::from_catalog(35).expect("valid extended model 35");
        assert_eq!(m0.catalog_index(), Some(0));
        assert_eq!(m34.catalog_index(), Some(34));
        assert_eq!(m35.catalog_index(), Some(35));
        assert_eq!(ModelId::from_raw(99).catalog_index(), Some(99));
        assert_eq!(ModelId::from_raw(-5).catalog_index(), None);

        let mut models = BTreeSet::new();
        models.insert(m34);
        models.insert(m0);
        let ordered_models: Vec<i32> = models.into_iter().map(ModelId::raw).collect();
        assert_eq!(ordered_models, vec![0, 34]);

        let mut bodies = BTreeSet::new();
        bodies.insert(BodyId::from_raw(12));
        bodies.insert(BodyId::from_raw(3));
        assert_eq!(
            bodies.into_iter().map(BodyId::raw).collect::<Vec<_>>(),
            vec![3, 12]
        );

        let item = ItemId::from(ObjectId::from_raw(142));
        assert_eq!(item.raw(), 142);
        let mut items = BTreeSet::new();
        items.insert(item);
        items.insert(ItemId::from_raw(100));
        assert_eq!(
            items.into_iter().map(ItemId::raw).collect::<Vec<_>>(),
            vec![100, 142]
        );

        let hit = SurfaceQueryHit {
            point: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            start_pos: [1.0, 2.0, 4.0],
            dir: [1.0, 2.0, 2.0],
            has_material: true,
            surface_kind: 2,
        };
        assert!(hit.has_material);
        assert_eq!(hit.surface_kind, 2);
        assert_eq!(hit.point, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn mover_id_generational_encoding_and_ordering() {
        assert_eq!(MoverId::new(0, 0), None);
        assert_eq!(MoverId::from_u64(0), None);
        assert_eq!(MoverId::from_u64(42), None);

        let a = MoverId::new(3, 1).expect("valid mover id");
        let b = MoverId::new(3, 2).expect("bumped generation");
        let c = MoverId::new(1, 1).expect("earlier slot");
        assert_ne!(a, b);
        assert_eq!(a.index(), 3);
        assert_eq!(a.generation(), 1);
        assert_eq!(MoverId::from_u64(a.to_u64()), Some(a));
        assert_eq!(MoverId::from_u64(b.to_u64()), Some(b));

        let mut set = BTreeSet::new();
        set.insert(b);
        set.insert(a);
        set.insert(c);
        let ordered: Vec<MoverId> = set.into_iter().collect();
        assert_eq!(ordered, vec![c, a, b]);
    }

    #[test]
    fn cab_id_generational_encoding_and_ordering() {
        assert_eq!(CabId::new(0, 0), None);
        assert_eq!(CabId::from_u64(0), None);
        assert_eq!(CabId::from_u64(99), None);

        let a = CabId::new(4, 1).expect("valid cab id");
        let b = CabId::new(4, 2).expect("bumped generation");
        let c = CabId::new(2, 1).expect("earlier slot");
        assert_ne!(a, b);
        assert_eq!(a.index(), 4);
        assert_eq!(a.generation(), 1);
        assert_eq!(CabId::from_u64(a.to_u64()), Some(a));
        assert_eq!(CabId::from_u64(b.to_u64()), Some(b));

        let mut set = BTreeSet::new();
        set.insert(b);
        set.insert(a);
        set.insert(c);
        let ordered: Vec<CabId> = set.into_iter().collect();
        assert_eq!(ordered, vec![c, a, b]);
    }

    #[test]
    fn truck_car_id_generational_encoding_and_ordering() {
        assert_eq!(TruckCarId::new(0, 0), None);
        assert_eq!(TruckCarId::from_u64(0), None);
        assert_eq!(TruckCarId::from_u64(77), None);

        let a = TruckCarId::new(5, 1).expect("valid truck car id");
        let b = TruckCarId::new(5, 2).expect("bumped generation");
        let c = TruckCarId::new(1, 1).expect("earlier slot");
        assert_ne!(a, b);
        assert_eq!(a.index(), 5);
        assert_eq!(a.generation(), 1);
        assert_eq!(TruckCarId::from_u64(a.to_u64()), Some(a));
        assert_eq!(TruckCarId::from_u64(b.to_u64()), Some(b));

        let mut set = BTreeSet::new();
        set.insert(b);
        set.insert(a);
        set.insert(c);
        let ordered: Vec<TruckCarId> = set.into_iter().collect();
        assert_eq!(ordered, vec![c, a, b]);
    }
}
