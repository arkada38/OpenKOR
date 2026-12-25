---
name: remaster-retail-cabin
description: >-
  End-to-end workflow for faithfully remastering any of the 28 retail Hard Truck 2
  CABINES.B3D cabins into an OpenKOR native CubeMap mod (`COMMON/cabs/<Prefix>/`)
  using `tools/cubemap_cab.py`, projective tilted-panel hybrid gauges, straight
  4x-SSAA window cutouts, clean night emissive masks, and 1:1 visual audits.
  Use when remastering, polishing, or debugging a retail cabin interior in OpenKOR.
---

# Remastering Retail Cabins into OpenKOR CubeMap Mods (`DEV-051`)

Follow this procedure when remastering any of the 28 original `COMMON/CABINES.B3D`
cabins into `COMMON/cabs/<Prefix>/` (never reinvent retail cabins from scratch in
3D or `sphere360`, and never commit retail or generated mod assets to git).

## Core Principles

1. **Preserve the 2001 original soul & geometry**:
   - Retail cabins keep their 3D front layers (`*Rule`, live needles, `RadarDetector`)
     and 3D back layers (hood, wipers, curved rain glass); CubeMap replaces only the
     cylinder shell (`COMMON/cabs/<Prefix>/{front,left,right,top[,bottom][,back]}.png`).
   - Never edit individual distorted retail tiles in isolation — stitch or extract
     flat undistorted pinhole views first so inter-tile seams (cut keys, shifted vents)
     are repaired cleanly.
2. **Hybrid photorealistic gauges (never paint synthetic grey bezels)**:
   - Keep 100% of the real HD photorealistic chrome bezels, lower plastic shelves, and
     pebble-grain vinyl bays untouched from the restored image.
   - Measure the 4 inner-molding corners of the tilted dashboard panel trapezoid on
     `front.png` and fit a `3x3` projective homography (`_solve_homography`) at the
     panel's true physical aspect ratio (where real chrome bezels map to true circles).
   - Replace **strictly the matte-black dial interiors** (`r <= r_inner`, stopping
     cleanly above the real lower shelf lip, feathered into the inner bezel shadow)
     with 4x-SSAA vector scales/Cyrillic labels/icons locked to exact B3D
     `SpeedSpace`/`TachoSpace`/`FuelArrowSpace` projections (`< 0.5 px`).
   - Keep numeral radius clear of the chrome rim (`r_lbl ~= 0.78 * R`), add subtle
     inner-bezel AO + faint curved glass sheen, and draw a realistic weathered
     non-zero mechanical roller odometer (never `000000`).
3. **Straight window seals & zero alpha fringes**:
   - 1-bit retail window masks create staircases that small Gaussian blur turns into
     wavy edges and dark bumps. On flat CubeMap faces, straight 3D window frames and
     pillars are straight line segments: refine window cutouts with 4x-SSAA
     straight-line + rounded-corner polygons aligned to `< 0.5 px` across `+-45°`
     seams (`left|front`, `front|right`), then dilate strictly opaque RGB
     (`alpha >= 220`) outward so bilinear filtering never creates dark rims.
4. **Strict dial/switch-only `*_emissive.png` masks**:
   - Never let an emissive ROI cover sunlit vinyl dashboard brows or smooth plastic
     trim (causes sharp rectangular light cutoffs at night). Restrict switch emissive
     extraction strictly to pure-black switch/radio apertures (`bg < 0.18`) with
     feathered ROI borders.

## Workflow Steps

1. **Extract flat views + B3D CAD guides** (use `uv run --offline`, omitting `python`
   so PEP 723 dependencies load):
   ```bash
   uv run --offline tools/cubemap_cab.py extract \
     --game-dir /path/to/game --cabin <CabName> --out-dir <work_dir>
   ```
2. **Restore flat views or a unified HD panorama**, repairing original retail seam
   bugs while matching original colors, matte/satin 2001 materials, and layout.
3. **Pack CubeMap faces + PBR sidecars + seam audit sheet** into an external mod dir:
   ```bash
   uv run --offline tools/cubemap_cab.py pack \
     --game-dir /path/to/game --cabin <CabName> \
     --panorama <hd_pano.png> --vector-gauges --smooth-alpha \
     --out-dir /path/to/mods/<mod_name> --audit-sheet <work_dir>/audit.png
   ```
4. **Mandatory 1:1 visual audit before delivery** — inspect zoomed crops of:
   - `+-45°` face seams (`left|front`, `front|right`) for both texture AND lighting continuity;
   - Instrument cluster daytime AND `front_emissive.png` (zero old-digit remnants,
     zero bezel clipping, zero vinyl glow cutoffs, dead-center B3D needle pivots);
   - Window rubber seals (straight edges, zero bumps/staircases, zero dark fringes);
   - Live in-game frames (day forward, `+-45°` side look, heavy rain + wipers, night
     `23:00` + headlights ON, and `Classic` preset bypass).
5. **Verify & hot-reload in OpenKOR**:
   - Run `uv run --offline tools/cubemap_cab.py --self-test`.
   - Test live with `--mod-dir /path/to/mods/<mod_name>` and iterate via **`Ctrl+F5`**
     or `F11` `[x] АвтоКаб` (bare `F5` is retail CB Radio).
