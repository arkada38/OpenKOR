---
name: remaster-retail-cabin
description: >-
  End-to-end workflow for faithfully remastering any of the 28 retail Hard Truck 2
  CABINES.B3D cabins into an OpenKOR native CubeMap mod (`COMMON/cabs/<Prefix>/`)
  using `tools/cubemap_cab.py`, projective tilted-panel hybrid gauges, straight
  4x-SSAA window cutouts, clean night emissive masks, HD `*Rule` steering wheels,
  B3D/vehicle.tech 0%/50%/100% needle sweep audits, and 1:1 visual audits.
  Use when remastering, polishing, or debugging a retail cabin interior in OpenKOR.
---

# Remastering Retail Cabins into OpenKOR CubeMap Mods (`DEV-051`)

Follow this procedure when remastering any of the 28 original `COMMON/CABINES.B3D`
cabins into `COMMON/cabs/<Prefix>/` (never reinvent retail cabins from scratch in
3D or `sphere360`, and never commit retail or generated mod assets to git).

## Core Principles

1. **Preserve the 2001 original soul, geometry, and 18 unique interiors**:
   - Retail cabins keep their 3D front layers (`*Rule`, live needles, `RadarDetector`)
     and 3D back layers (hood, wipers, curved rain glass); CubeMap replaces only the
     cylinder shell (`COMMON/cabs/<Prefix>/{front,left,right,top[,bottom][,back]}.png`).
   - Across all 28 retail cabins there are **18 unique interiors** (15 trucks + 3 shared
     passenger/SUV interiors with bit-identical geometry and B3D pivots):
     - `BMW` = `BMWpolice`, `Avensis`, `Megan`, `Volga`
     - `Pickup` = `Offroad`, `Fiat`, `Marera`, `Oka` (only 2 live pivots: `Speed` + `Tacho`, no animated `Fuel`)
     - `Patrol` = `Mini`, `Van`
   - Never edit individual distorted retail tiles in isolation — stitch a continuous
     cylindrical panorama first (for seamless `±45°` lighting and grain across all faces),
     then restore a flat undistorted `front.png` dashboard/cluster crop (`16:9`, widened
     when auxiliary dials sit near borders) feathered strictly inside opaque pixels.
   - When AI-restoring wide `±145°` panoramas (`2.625:1`, e.g., `Daf`, `Mercedes`,
     `Peterbilt`, `International`, `Scorpion`, `BMW`), check returned image dimensions
     and crop any `16:9` vertical letterboxing/outpainting before alignment so edge
     correlation stays high (`shift ~= (0, 0) px`).
2. **Exact needle hubs, sweep arcs (`0%/50%/100%`), and hybrid photorealistic gauges**:
   - Keep 100% of the real HD photorealistic chrome bezels, lower plastic shelves, and
     pebble-grain vinyl/woodgrain bays untouched from the restored image.
   - **Never paint needles on live animated dials** (`Speed`, `Tacho`, and `Fuel` where
     present — render clean matte center hubs only); keep crisp static needles on
     non-animated auxiliary dials.
   - Always verify **both pivot centers (`< 1 px`) AND full angular sweeps (`0% / 50% / 100%`)**
     using `tools/cubemap_cab.py needle-audit` (projects live 3D `CABINES.B3D` needle
     tips via `vehicle.tech` `gauge_params_2056` and `Mat3x4::rotation_y(angle) * rest_mat`).
     AI restoration frequently narrows asymmetric fuel arcs (e.g., `Reno` 170°,
     `Scorpion` 250°, `Mercedes` 170°): redraw any drifting arc at 4×-SSAA strictly
     inside its dial well locked to the exact B3D `0%`/`50%`/`100%` ray angles.
   - For projective tilted panels (e.g., `ZilCab`), fit a `3x3` homography
     (`_solve_homography`) at the panel's true physical aspect ratio, replace only matte
     dial interiors (`r <= r_inner`, feathered into inner bezel shadow, numerals clear of
     bezel at `r_lbl ~= 0.78 * R`), add subtle inner-bezel AO + faint glass sheen, and
     use a weathered non-zero mechanical roller odometer (never `000000`).
3. **Remaster `*Rule` steering wheels too (`COMMON/txr/<stem>.png`)**:
   - Retail `*Rule` textures are only `128×128`; classical 4× upscaling leaves them blurry
     in front of a `2048²` CubeMap dashboard.
   - AI-remaster each cabin's `*Rule` texture to `1024×1024` RGBA (+ OpenGL `+Y`
     `*_normal.png` and grounded matte `*_roughness.png`) in `COMMON/txr/`, aligning
     hub center to `(0, 0) px` over a solid `#FFFFFF` backdrop, cutting clean
     flood-filled anti-aliased alpha guided by the retail silhouette, dilating opaque
     rim RGB outward, and auditing on **both sky-blue and dark backgrounds** (zero halo).
   - Keep non-cylinder 3D needle textures in `COMMON/txr/` (never copy cylinder wall tiles
     that CubeMap already replaces).
4. **Straight window seals & zero alpha fringes**:
   - Strip isolated 1-bit retail alpha specks inside windows (e.g., floating windshield
     bars like `ScaniaCab`), smooth staircases with 4×-SSAA straight-line/rounded-corner
     polygons or contour smoothing aligned to `< 0.5 px` across `±45°` seams
     (`left|front`, `front|right`), strip any `#FFFFFF` AI backdrop bleed along window
     borders, and dilate strictly opaque RGB (`alpha >= 220`) outward (`10–16` passes) so
     bilinear filtering never creates white or dark rims.
5. **Strict aperture-masked `*_emissive.png` (zero vinyl/woodgrain/chrome glow)**:
   - Never let an emissive ROI cover sunlit vinyl brows, burl woodgrain, or bright
     chrome bezel rims. On woodgrain or chrome-bezel clusters (`Peterbilt`, `Daf`,
     `Freightliner`, `Kamaz`, `BMW`, `Scorpion`), mask `front_emissive.png` strictly to
     inner dial circles/ellipses, warning-bar polygons, and pure-black switch/radio
     apertures (`bg < 0.18`) with feathered edges.

## Workflow Steps

1. **Extract flat views / stitched panorama + B3D CAD guides** (use `uv run --offline`,
   omitting `python` so PEP 723 dependencies load):
   ```bash
   uv run --offline tools/cubemap_cab.py extract \
     --game-dir /path/to/game --cabin <CabName> --out-dir <work_dir>
   ```
2. **Restore HD panorama, flat cluster patch, and `1024×1024` `*Rule` steering wheel**,
   preserving 2001 matte/satin materials, original colors, needle-free live dials, and
   exact silhouette/pivot alignment.
3. **Pack CubeMap faces + PBR sidecars + seam audit sheet** into an external mod dir
   (copying packed folders to identical-geometry alias prefixes when applicable):
   ```bash
   uv run --offline tools/cubemap_cab.py pack \
     --game-dir /path/to/game --cabin <CabName> \
     --panorama <hd_pano.png> --vector-gauges --smooth-alpha \
     --out-dir /path/to/mods/<mod_name> --audit-sheet <work_dir>/audit.png
   ```
4. **Run B3D + `vehicle.tech` needle-sweep audit (`0% / 50% / 100%`)**:
   ```bash
   uv run --offline tools/cubemap_cab.py needle-audit \
     --game-dir /path/to/game --cabin <CabName> \
     --front-png /path/to/mods/<mod_name>/COMMON/cabs/<Prefix>/front.png \
     --out <work_dir>/needles.png
   ```
   (Use `--all --mod-dir /path/to/mods/<mod_name> --out-dir <dir>` to audit all 28 cabins.)
5. **Mandatory 1:1 visual audit before delivery** — inspect zoomed crops of:
   - `±45°` face seams (`left|front`, `front|right`) for texture AND lighting continuity;
   - `needles.png`: GREEN (`0%`), YELLOW (`50%`), and RED (`100%`) rays hit exact scale
     marks with zero painted needles on live dials and dead-center B3D pivots;
   - `front_emissive.png` (and `right_emissive.png` if present): zero old-digit remnants,
     zero chrome bezel/woodgrain/vinyl glow leaks, zero rectangular glow cutoffs;
   - Window rubber seals (smooth edges, zero specks/staircases, zero white/dark halos);
   - `*Rule` steering wheel over both sky-blue and dark backdrops (centered, crisp logo,
     zero rim halo);
   - Live in-game frames (day forward, `±45°` side look, heavy rain + wipers, night
     `23:00` + headlights ON, and `Classic` preset bypass).
6. **Verify & hot-reload in OpenKOR**:
   - Run `uv run --offline tools/cubemap_cab.py --self-test`.
   - Test live with `--mod-dir /path/to/mods/<mod_name>` and iterate via **`Ctrl+F5`**
     or `F11` `[x] АвтоКаб` (bare `F5` is retail CB Radio).
