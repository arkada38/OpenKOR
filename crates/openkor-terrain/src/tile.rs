//! Retail 3×3 257×257 diagonal terrain tile addressing and cell indexing.

/// Samples per side in each 257×257 terrain height/normal tile.
pub const TILE_DIM: u32 = 257;

/// Total samples in one 257×257 terrain tile (`257 * 257 = 66_049`).
pub const TILE_CELLS: usize = (TILE_DIM as usize) * (TILE_DIM as usize);

/// Resolved terrain tile slot (`0..=2`) and flat cell offset (`0..66_049`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileLocation {
    pub tile_index: usize,
    pub cell_offset: usize,
}

/// Maps grid coordinate `(x, y)` onto the retail 3×3 tile slot (`0`, `1`, or `2`).
///
/// Preserves exact unsigned wrapping arithmetic (`wrapping_sub`) so out-of-range
/// `u32` inputs match retail x86 `sub; cmp; jbe` without debug overflow panics.
#[inline]
pub const fn select_tile(x: u32, y: u32) -> usize {
    let tx = x / TILE_DIM;
    let ty = y / TILE_DIM;
    if tx == 3 || ty == 3 {
        return 1;
    }
    if 2u32.wrapping_sub(tx) != ty {
        return 2;
    }
    if tx == 0 {
        if ty == 2 && 771u32.wrapping_sub(y) <= 257u32.wrapping_sub(x) {
            1
        } else {
            0
        }
    } else if tx == 2 && ty == 0 {
        if 771u32.wrapping_sub(x) <= 257u32.wrapping_sub(y) {
            1
        } else {
            0
        }
    } else {
        0
    }
}

/// Computes the flat sample offset `(x % 257) * 257 + (y % 257)` inside a tile.
#[inline]
pub const fn cell_offset(x: u32, y: u32) -> usize {
    ((x % TILE_DIM) * TILE_DIM + (y % TILE_DIM)) as usize
}

/// Resolves both tile index (`0..=2`) and flat cell offset (`0..66_049`) for `(x, y)`.
#[inline]
pub const fn tile_location(x: u32, y: u32) -> TileLocation {
    TileLocation {
        tile_index: select_tile(x, y),
        cell_offset: cell_offset(x, y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_selector_matches_retail_3x3_layout_and_diagonal_corners() {
        // Off-diagonal tiles (2 - tx != ty) map to tile 2
        assert_eq!(select_tile(0, 0), 2);
        assert_eq!(select_tile(100, 100), 2);
        assert_eq!(select_tile(256, 256), 2);
        assert_eq!(select_tile(257, 0), 2);
        assert_eq!(select_tile(514, 514), 2);
        assert_eq!(select_tile(770, 770), 2);

        // Center diagonal tile (tx == 1, ty == 1) always maps to tile 0
        assert_eq!(select_tile(257, 257), 0);
        assert_eq!(select_tile(400, 400), 0);
        assert_eq!(select_tile(513, 513), 0);

        // Diagonal corner (tx == 0, ty == 2): 771 - y <= 257 - x => tile 1, else tile 0
        // At x = 0, y = 514: 771 - 514 = 257 <= 257 - 0 = 257 -> tile 1 (equality boundary)
        assert_eq!(select_tile(0, 514), 1);
        // At x = 1, y = 514: 771 - 514 = 257 <= 256 is false -> tile 0
        assert_eq!(select_tile(1, 514), 0);
        // At x = 0, y = 770: 1 <= 257 -> tile 1
        assert_eq!(select_tile(0, 770), 1);
        // At x = 256, y = 770: 1 <= 1 -> tile 1
        assert_eq!(select_tile(256, 770), 1);
        // At x = 256, y = 769: 2 <= 1 is false -> tile 0
        assert_eq!(select_tile(256, 769), 0);

        // Symmetric diagonal corner (tx == 2, ty == 0): 771 - x <= 257 - y => tile 1, else 0
        assert_eq!(select_tile(514, 0), 1);
        assert_eq!(select_tile(514, 1), 0);
        assert_eq!(select_tile(770, 256), 1);
        assert_eq!(select_tile(769, 256), 0);

        // Outer border (tx == 3 || ty == 3) maps to tile 1
        assert_eq!(select_tile(771, 0), 1);
        assert_eq!(select_tile(0, 771), 1);
        assert_eq!(select_tile(1027, 1027), 1);
    }

    #[test]
    fn tile_selector_large_u32_wrapping_never_panics() {
        // tx = 4 (>= 4 wraps 2 - tx to u32::MAX - 1)
        assert_eq!(select_tile(1028, 0), 2);
        // Matching wrapped ty = 2u32.wrapping_sub(4) = u32::MAX - 1 (unreachable via y / 257)
        assert_eq!(select_tile(u32::MAX, u32::MAX), 2);
        assert_eq!(select_tile(u32::MAX, 771), 1);
        assert_eq!(select_tile(771, u32::MAX), 1);
    }

    #[test]
    fn cell_offset_wraps_modulo_257() {
        assert_eq!(cell_offset(0, 0), 0);
        assert_eq!(cell_offset(0, 256), 256);
        assert_eq!(cell_offset(1, 0), 257);
        assert_eq!(cell_offset(256, 256), TILE_CELLS - 1);
        assert_eq!(cell_offset(257, 257), 0);
        assert_eq!(cell_offset(514, 770), 256);

        let loc = tile_location(514, 0);
        assert_eq!(loc.tile_index, 1);
        assert_eq!(loc.cell_offset, 0);
    }
}
