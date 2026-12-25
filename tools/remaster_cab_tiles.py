#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow", "numpy"]
# ///
"""Honest seam-free HD remaster pipeline for Hard Truck 2 retail cylinder cabins (DEV-050).

Reads any of the 28 retail cabins from `COMMON/CABINES.B3D` + `COMMON/CABINES.RES`, stitches
multi-island and 90-degree-rotated cylinder UV atlases via per-triangle barycentric affine
rasterization into a continuous cylindrical panorama, performs structure-preserving 4x HD
remastering (de-banding, edge-preserving detail sharpening, subtle matte vinyl grain, locked
alpha-window cutouts, and grounded PBR sidecars), and slices back into seam-free
`COMMON/txr/<stem>.png` + `_normal.png` / `_roughness.png` / `_emissive.png` while preserving
all non-cylinder UV islands (such as gauge needles in `CabZil_14` and `*Rule` steering wheels).

Usage:
  uv run --offline tools/remaster_cab_tiles.py --self-test
  uv run --offline tools/remaster_cab_tiles.py --game-dir /path/to/game --cabin ZilCab --out-dir /path/to/mod
  uv run --offline tools/remaster_cab_tiles.py stitch --game-dir /path/to/game --cabin ZilCab --out-dir /path/to/work
  uv run --offline tools/remaster_cab_tiles.py slice --game-dir /path/to/game --cabin ZilCab --panorama /path/to/work/panorama.png --out-dir /path/to/mod
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageFilter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import b3d_to_glb as b3d  # noqa: E402


@dataclass
class CylTriangle:
    tex_stem: str
    # (theta_rad, z) per vertex: theta = atan2(x, y) in [-pi, pi]
    tz: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    # (u, v) in [0, 1] per vertex
    uv: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]


@dataclass
class TileSource:
    stem: str
    width: int
    height: int
    has_alpha: bool
    rgba: np.ndarray  # (H, W, 4) uint8


@dataclass
class CabinLayout:
    cabin_name: str
    prefix: str
    cab_radius: float
    theta_min: float
    theta_max: float
    z_min: float
    z_max: float
    triangles: List[CylTriangle]
    tiles: Dict[str, TileSource]
    non_cyl_uv_boxes: Dict[str, List[Tuple[float, float, float, float]]]
    gauge_centers_tz: List[Tuple[float, float]]
    rule_stems: Set[str] = field(default_factory=set)


def _normalize_tex_stem(entry_name: str) -> str:
    norm = entry_name.replace("\\", "/")
    while norm.startswith("./") or norm.startswith("/"):
        norm = norm[2:] if norm.startswith("./") else norm[1:]
    slash = norm.rfind("/")
    dot = norm.rfind(".")
    if dot > slash:
        norm = norm[:dot]
    return norm


def _find_node(nodes: Sequence[b3d.B3dNode], name: str) -> Optional[b3d.B3dNode]:
    target = name.lower()
    for n in nodes:
        if n.name.lower() == target:
            return n
        for sl in n.slots:
            hit = _find_node(sl, name)
            if hit is not None:
                return hit
    return None


def _list_all_cab_names(roots: Sequence[b3d.B3dNode]) -> List[str]:
    found: List[str] = []

    def walk(ns: Sequence[b3d.B3dNode]) -> None:
        for n in ns:
            if n.name.endswith("Cab") and n.kind in (4, 5):
                found.append(n.name)
            for sl in n.slots:
                walk(sl)

    walk(roots)
    return sorted(set(found))


def _triangulate_face(face: b3d.B3dFace) -> List[Tuple[b3d.B3dFaceVert, b3d.B3dFaceVert, b3d.B3dFaceVert]]:
    vs = face.verts
    if len(vs) < 3:
        return []
    tris = []
    if face.is_strip:
        for i in range(len(vs) - 2):
            if i % 2 == 0:
                tris.append((vs[i], vs[i + 1], vs[i + 2]))
            else:
                tris.append((vs[i + 1], vs[i], vs[i + 2]))
    else:
        for i in range(1, len(vs) - 1):
            tris.append((vs[0], vs[i], vs[i + 1]))
    return tris


def extract_cabin_layout(game_dir: Path, cabin_name: str) -> CabinLayout:
    cab_b3d_path = game_dir / "COMMON" / "CABINES.B3D"
    cab_res_path = game_dir / "COMMON" / "CABINES.RES"
    if not cab_b3d_path.is_file() or not cab_res_path.is_file():
        raise FileNotFoundError(f"Retail COMMON/CABINES.{{B3D,RES}} not found under {game_dir}")

    mat_names, roots = b3d.parse_b3d(cab_b3d_path.read_bytes())
    res = b3d.parse_scene_res(cab_res_path.read_bytes())
    res_mat_by_name = {m.name.lower(): m for m in res.materials}

    cab_root = _find_node(roots, cabin_name)
    if cab_root is None:
        available = ", ".join(_list_all_cab_names(roots))
        raise ValueError(f"Cabin '{cabin_name}' not found in CABINES.B3D. Available: {available}")

    prefix = cabin_name[:-3] if cabin_name.lower().endswith("cab") else cabin_name

    # Pass 1: measure direct-descendant cylinder radius (stop at kind 18 Instance links).
    direct_radii: List[float] = []

    def measure_walk(n: b3d.B3dNode) -> None:
        if n.kind == 18:
            return
        verts = n.data.get("vertices")
        if verts:
            for v in verts:
                direct_radii.append(math.hypot(v.pos[0], v.pos[1]))
        for sl in n.slots:
            for c in sl:
                measure_walk(c)

    measure_walk(cab_root)
    if not direct_radii:
        raise ValueError(f"Cabin '{cabin_name}' has no direct vertex groups")
    cab_radius = max(direct_radii)
    cyl_thresh = cab_radius * 0.75

    # Pass 2: collect cylinder triangles & non-cylinder card UV boxes.
    triangles: List[CylTriangle] = []
    tiles: Dict[str, TileSource] = {}
    non_cyl_uv_boxes: Dict[str, List[Tuple[float, float, float, float]]] = {}
    rule_stems: Set[str] = set()

    def ensure_tile(mat_idx: int) -> Optional[str]:
        if not (0 <= mat_idx < len(mat_names)):
            return None
        mname = mat_names[mat_idx]
        rm = res_mat_by_name.get(mname.lower())
        if rm is None or rm.tex_idx is None or not (0 <= rm.tex_idx < len(res.textures)):
            return None
        tname, raw = res.textures[rm.tex_idx]
        stem = _normalize_tex_stem(tname)
        if stem not in tiles:
            w, h, rgba_bytes, has_alpha = b3d.decode_txr_rgba8(raw)
            arr = np.frombuffer(rgba_bytes, dtype=np.uint8).reshape((h, w, 4)).copy()
            tiles[stem] = TileSource(stem=stem, width=w, height=h, has_alpha=has_alpha, rgba=arr)
        return stem

    def collect_walk(
        n: b3d.B3dNode, cur_verts: Optional[List[b3d.B3dVertex]], in_rule: bool = False
    ) -> None:
        if n.kind == 18:
            return
        in_rule = in_rule or "rule" in n.name.lower()
        if "vertices" in n.data and n.data["vertices"]:
            cur_verts = n.data["vertices"]
        if "faces" in n.data and n.data["faces"] and cur_verts:
            for face in n.data["faces"]:
                stem = ensure_tile(face.mat_idx)
                if stem is None:
                    continue
                if in_rule:
                    rule_stems.add(stem)
                for fv0, fv1, fv2 in _triangulate_face(face):
                    pts = []
                    uvs = []
                    valid = True
                    for fv in (fv0, fv1, fv2):
                        if not (0 <= fv.index < len(cur_verts)):
                            valid = False
                            break
                        v = cur_verts[fv.index]
                        pts.append(v.pos)
                        uv = fv.uvs[0] if fv.uvs else v.uv
                        uvs.append((float(uv[0]), float(uv[1])))
                    if not valid:
                        continue
                    is_cyl = all(math.hypot(p[0], p[1]) >= cyl_thresh for p in pts)
                    if is_cyl:
                        tz = tuple((math.atan2(p[0], p[1]), float(p[2])) for p in pts)
                        # Guard against triangles crossing +-pi seam (never happens on open cabs)
                        thetas = [t[0] for t in tz]
                        if max(thetas) - min(thetas) > math.pi:
                            continue
                        triangles.append(
                            CylTriangle(
                                tex_stem=stem,
                                tz=(tz[0], tz[1], tz[2]),
                                uv=(uvs[0], uvs[1], uvs[2]),
                            )
                        )
                    elif not in_rule:
                        us = [u[0] for u in uvs]
                        vs = [u[1] for u in uvs]
                        non_cyl_uv_boxes.setdefault(stem, []).append(
                            (min(us), min(vs), max(us), max(vs))
                        )
        for sl in n.slots:
            for c in sl:
                collect_walk(c, cur_verts, in_rule)

    collect_walk(cab_root, None)
    if not triangles:
        raise ValueError(f"Cabin '{cabin_name}' yielded zero cylinder triangles")

    all_t = [t[0] for tri in triangles for t in tri.tz]
    all_z = [t[1] for tri in triangles for t in tri.tz]

    # Locate gauge needle spaces (`{prefix}SpeedSpace`, `{prefix}TachoSpace`, `{prefix}FuelArrowSpace`)
    gauge_centers_tz: List[Tuple[float, float]] = []
    for suffix in ("SpeedSpace", "TachoSpace", "FuelArrowSpace"):
        sp = _find_node(roots, f"{prefix}{suffix}")
        if sp is not None and "mat" in sp.data:
            m = sp.data["mat"]
            if len(m) >= 12:
                gx, gy, gz = float(m[9]), float(m[10]), float(m[11])
                if math.hypot(gx, gy) > 0.1:
                    gauge_centers_tz.append((math.atan2(gx, gy), gz))

    return CabinLayout(
        cabin_name=cabin_name,
        prefix=prefix,
        cab_radius=cab_radius,
        theta_min=min(all_t),
        theta_max=max(all_t),
        z_min=min(all_z),
        z_max=max(all_z),
        triangles=triangles,
        tiles=tiles,
        non_cyl_uv_boxes=non_cyl_uv_boxes,
        gauge_centers_tz=gauge_centers_tz,
        rule_stems=rule_stems,
    )


def dilate_transparent_rgb(rgba: np.ndarray, passes: int = 3) -> np.ndarray:
    """Fills RGB of transparent (`alpha == 0`) border pixels from adjacent opaque pixels."""
    out = rgba.copy()
    alpha = out[:, :, 3]
    if np.all(alpha > 0) or np.all(alpha == 0):
        return out
    known = alpha > 0
    rgb = out[:, :, :3].astype(np.float32)
    for _ in range(passes):
        if np.all(known):
            break
        k_f = known.astype(np.float32)
        acc = np.zeros_like(rgb)
        wt = np.zeros_like(k_f)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys_src = slice(max(0, -dy), rgb.shape[0] - max(0, dy))
                xs_src = slice(max(0, -dx), rgb.shape[1] - max(0, dx))
                ys_dst = slice(max(0, dy), rgb.shape[0] - max(0, -dy))
                xs_dst = slice(max(0, dx), rgb.shape[1] - max(0, -dx))
                m = k_f[ys_src, xs_src]
                acc[ys_dst, xs_dst] += rgb[ys_src, xs_src] * m[:, :, None]
                wt[ys_dst, xs_dst] += m
        fill = (~known) & (wt > 0)
        rgb[fill] = acc[fill] / wt[fill, None]
        known = known | fill
    out[:, :, :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return out


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sample of `(H, W, C)` float32 array at pixel coords `(xs, ys)`."""
    h, w = img.shape[:2]
    x = np.clip(xs, 0.0, w - 1.0001)
    y = np.clip(ys, 0.0, h - 1.0001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


def _rasterize_tri_barycentric(
    dst_w: int,
    dst_h: int,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    pad_px: int = 1,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Returns `(py, px, w0, w1, w2)` for all pixel centers inside triangle `(p0, p1, p2)`."""
    min_x = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))) - pad_px)
    max_x = min(dst_w - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))) + pad_px)
    min_y = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))) - pad_px)
    max_y = min(dst_h - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))) + pad_px)
    if max_x < min_x or max_y < min_y:
        return None
    det = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
    if abs(det) < 1e-8:
        return None
    inv_det = 1.0 / det
    xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
    ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) * inv_det
    w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) * inv_det
    w2 = 1.0 - w0 - w1
    eps = -1e-3
    mask = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
    if not np.any(mask):
        return None
    py, px = np.nonzero(mask)
    return (
        py + min_y,
        px + min_x,
        np.clip(w0[mask], 0.0, 1.0),
        np.clip(w1[mask], 0.0, 1.0),
        np.clip(w2[mask], 0.0, 1.0),
    )


def _compute_pano_dims(layout: CabinLayout, scale: int) -> Tuple[int, int]:
    """Computes panorama pixel dimensions matching `scale`x native cylinder texel density."""
    # Estimate native pixels-per-radian and pixels-per-meter from all cylinder triangles.
    ppr_samples: List[float] = []
    ppm_samples: List[float] = []
    for tri in layout.triangles:
        tile = layout.tiles[tri.tex_stem]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            dt = abs(tri.tz[j][0] - tri.tz[i][0])
            dz = abs(tri.tz[j][1] - tri.tz[i][1])
            du = (tri.uv[j][0] - tri.uv[i][0]) * tile.width
            dv = (tri.uv[j][1] - tri.uv[i][1]) * tile.height
            d_px = math.hypot(du, dv)
            if dt > 0.04 and dz < 0.05:
                ppr_samples.append(d_px / dt)
            if dz > 0.05 and dt < 0.04:
                ppm_samples.append(d_px / dz)
    ppr = float(np.median(ppr_samples)) if ppr_samples else 340.0
    ppm = float(np.median(ppm_samples)) if ppm_samples else 280.0
    span_t = max(layout.theta_max - layout.theta_min, 0.5)
    span_z = max(layout.z_max - layout.z_min, 0.5)
    w = int(round(span_t * ppr * scale))
    h = int(round(span_z * ppm * scale))
    # Clamp to practical bounds (multiple of 8)
    w = max(512, min(4096, (w + 7) & ~7))
    h = max(256, min(2048, (h + 7) & ~7))
    return w, h


def _tz_to_pano_px(
    theta: float, z: float, layout: CabinLayout, pano_w: int, pano_h: int
) -> Tuple[float, float]:
    span_t = max(layout.theta_max - layout.theta_min, 1e-4)
    span_z = max(layout.z_max - layout.z_min, 1e-4)
    px = (theta - layout.theta_min) / span_t * pano_w
    py = (layout.z_max - z) / span_z * pano_h
    return px, py


def stitch_panorama(
    layout: CabinLayout, scale: int = 1
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Stitches all cylinder triangles into a continuous `(pano_rgba_u8, pano_cov_bool, (w, h))`."""
    pano_w, pano_h = _compute_pano_dims(layout, scale)
    acc_rgb = np.zeros((pano_h, pano_w, 3), dtype=np.float32)
    acc_a = np.zeros((pano_h, pano_w), dtype=np.float32)
    acc_w = np.zeros((pano_h, pano_w), dtype=np.float32)

    dilated_tiles: Dict[str, np.ndarray] = {
        stem: dilate_transparent_rgb(t.rgba, passes=4).astype(np.float32)
        for stem, t in layout.tiles.items()
    }

    for tri in layout.triangles:
        src = dilated_tiles[tri.tex_stem]
        th, tw = src.shape[:2]
        p0 = _tz_to_pano_px(tri.tz[0][0], tri.tz[0][1], layout, pano_w, pano_h)
        p1 = _tz_to_pano_px(tri.tz[1][0], tri.tz[1][1], layout, pano_w, pano_h)
        p2 = _tz_to_pano_px(tri.tz[2][0], tri.tz[2][1], layout, pano_w, pano_h)
        res = _rasterize_tri_barycentric(pano_w, pano_h, p0, p1, p2, pad_px=1)
        if res is None:
            continue
        py, px, w0, w1, w2 = res
        u = w0 * tri.uv[0][0] + w1 * tri.uv[1][0] + w2 * tri.uv[2][0]
        v = w0 * tri.uv[0][1] + w1 * tri.uv[1][1] + w2 * tri.uv[2][1]
        sx = u * tw - 0.5
        sy = v * th - 0.5
        samp = _bilinear_sample(src, sx, sy)
        acc_rgb[py, px] += samp[:, :3]
        acc_a[py, px] += samp[:, 3]
        acc_w[py, px] += 1.0

    cov = acc_w > 0.0
    pano = np.zeros((pano_h, pano_w, 4), dtype=np.uint8)
    if np.any(cov):
        pano[:, :, :3][cov] = np.clip(
            np.rint(acc_rgb[cov] / acc_w[cov, None]), 0, 255
        ).astype(np.uint8)
        pano[:, :, 3][cov] = np.clip(np.rint(acc_a[cov] / acc_w[cov]), 0, 255).astype(np.uint8)
    pano = dilate_transparent_rgb(pano, passes=6)
    return pano, cov, (pano_w, pano_h)


def _edge_preserving_deband(rgb_f: np.ndarray, sigma_spatial: float = 1.4, sigma_range: float = 10.0) -> np.ndarray:
    """Fast bilateral-approximation de-banding that removes 16-bit RGB565/ARGB4444 stair-stepping
    while locking crisp dial numerals, gauge ticks, and switch edges."""
    img = Image.fromarray(np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8), mode="RGB")
    blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=sigma_spatial)), dtype=np.float32)
    diff = np.linalg.norm(rgb_f - blurred, axis=2)
    # Smooth weight ~1 on low-contrast 16-bit banding steps, ~0 on real edges/text
    w = np.exp(-0.5 * (diff / max(sigma_range, 1.0)) ** 2)
    return rgb_f * (1.0 - 0.65 * w[:, :, None]) + blurred * (0.65 * w[:, :, None])


def smooth_cutout_alpha(rgba_u8: np.ndarray, scale: int = 4) -> np.ndarray:
    """Eliminates 1-bit retail alpha staircases ('лесенка') along window/pillar cutouts by
    smoothing the binary alpha contour with a scale-matched Gaussian level-set and applying a
    clean ~2.5px anti-aliased ramp around 0.5 while dilating strictly opaque interior RGB."""
    if scale <= 1 or (rgba_u8[:, :, 3] >= 250).all():
        return rgba_u8
    out = rgba_u8.copy()
    # 1. Dilate strictly interior opaque RGB (alpha >= 200) outwards before softening alpha so
    #    no dark/gray window fringe bleeds into anti-aliased border pixels.
    rgb_src = rgba_u8.copy()
    rgb_src[:, :, 3] = np.where(rgba_u8[:, :, 3] >= 200, 255, 0).astype(np.uint8)
    rgb_dil = dilate_transparent_rgb(rgb_src, passes=max(6, scale * 2))
    out[:, :, :3] = rgb_dil[:, :, :3]

    # 2. Smooth the binary 1-bit staircase contour at radius ~= 1.1 * scale so diagonal window
    #    frames and A-pillars become smooth straight/curved iso-contours under 4x MSAA A2C.
    a_bin = np.where(rgba_u8[:, :, 3] >= 128, 255, 0).astype(np.uint8)
    radius = max(1.5, 1.1 * float(scale))
    a_blur = (
        np.asarray(Image.fromarray(a_bin, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
        / 255.0
    )
    a_aa = np.clip((a_blur - 0.5) * 4.0 + 0.5, 0.0, 1.0)
    out[:, :, 3] = np.clip(np.rint(a_aa * 255.0), 0, 255).astype(np.uint8)
    return out


def _enhance_rgb_4x(
    rgba_u8: np.ndarray,
    scale: int,
    add_grain: bool = True,
    seed: int = 2001,
    smooth_alpha: bool = False,
) -> np.ndarray:
    """Structure-preserving `scale`x HD enhancement with zero generative hallucination."""
    h, w = rgba_u8.shape[:2]
    dst_w, dst_h = w * scale, h * scale

    dilated = dilate_transparent_rgb(rgba_u8, passes=4)
    rgb_img = Image.fromarray(dilated[:, :, :3], mode="RGB")
    alpha_img = Image.fromarray(rgba_u8[:, :, 3], mode="L")

    up_rgb = np.asarray(rgb_img.resize((dst_w, dst_h), Image.Resampling.LANCZOS), dtype=np.float32)
    up_alpha = np.asarray(alpha_img.resize((dst_w, dst_h), Image.Resampling.LANCZOS), dtype=np.float32)

    # 1. Clean 16-bit RGB565/ARGB4444 quantization banding on smooth surfaces only.
    clean = _edge_preserving_deband(up_rgb, sigma_spatial=1.6, sigma_range=11.0)

    # 2. Multi-scale unsharp edge restoration (medium bevels + fine dial/switch details).
    clean_pil = Image.fromarray(np.clip(np.rint(clean), 0, 255).astype(np.uint8), mode="RGB")
    blur_med = np.asarray(clean_pil.filter(ImageFilter.GaussianBlur(radius=1.8)), dtype=np.float32)
    blur_fine = np.asarray(clean_pil.filter(ImageFilter.GaussianBlur(radius=0.75)), dtype=np.float32)
    detail_med = clean - blur_med
    detail_fine = clean - blur_fine
    # Clamp halos to prevent ringing around dark/bright borders
    sharp = clean + np.clip(detail_med * 0.45, -24.0, 24.0) + np.clip(detail_fine * 0.35, -18.0, 18.0)

    # 3. Subtle matte vinyl/plastic micro-grain (deterministic, suppressed on bright dial numerals).
    if add_grain:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 1.9, size=(dst_h, dst_w)).astype(np.float32)
        luma = 0.299 * sharp[:, :, 0] + 0.587 * sharp[:, :, 1] + 0.114 * sharp[:, :, 2]
        # Suppress grain on very dark shadows, bright highlights/numerals, and transparent windows
        grain_mask = np.clip((luma - 14.0) / 30.0, 0.0, 1.0) * np.clip((185.0 - luma) / 55.0, 0.0, 1.0)
        grain_mask *= np.clip((up_alpha - 220.0) / 35.0, 0.0, 1.0)
        sharp = sharp + (noise * grain_mask)[:, :, None]

    # 4. Lock alpha cutout cleanly (with optional SDF-like contour smoothing for cylinder panoramas)
    alpha_out = np.where(up_alpha <= 10.0, 0.0, np.where(up_alpha >= 245.0, 255.0, up_alpha))
    out = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(np.rint(sharp), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.rint(alpha_out), 0, 255).astype(np.uint8)
    if smooth_alpha and scale > 1:
        return smooth_cutout_alpha(out, scale=scale)
    return dilate_transparent_rgb(out, passes=4)


def build_panorama_pbr_maps(
    pano_hd: np.ndarray, layout: CabinLayout
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates grounded 2001-accurate `(normal_xyz_f32, roughness_u8, emissive_rgb_u8)` on the HD panorama."""
    h, w = pano_hd.shape[:2]
    rgb = pano_hd[:, :, :3].astype(np.float32) / 255.0
    alpha = pano_hd[:, :, 3].astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1. Subtle Sobel/Scharr normal map (suppressed near window edges to avoid alpha-cutout ridges)
    alpha_eroded = np.asarray(
        Image.fromarray((alpha > 0.92).astype(np.uint8) * 255, mode="L").filter(
            ImageFilter.MinFilter(size=5)
        ),
        dtype=np.float32,
    ) / 255.0
    # Slight smooth before derivative so normal map captures tactile vinyl/bevel form without pixel noise
    luma_smooth = np.asarray(
        Image.fromarray(np.clip(luma * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=1.0)
        ),
        dtype=np.float32,
    ) / 255.0
    gx = np.zeros_like(luma_smooth)
    gy = np.zeros_like(luma_smooth)
    gx[:, 1:-1] = (luma_smooth[:, 2:] - luma_smooth[:, :-2]) * 0.5
    gy[1:-1, :] = (luma_smooth[2:, :] - luma_smooth[:-2, :]) * 0.5
    strength = 1.15 * alpha_eroded
    nx = np.clip(-gx * strength, -0.65, 0.65)
    ny = np.clip(-gy * strength, -0.65, 0.65)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.25))
    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_xyz = np.stack([nx / norm_len, ny / norm_len, nz / norm_len], axis=-1).astype(np.float32)

    # 2. Grounded matte/satin roughness (0.72..0.88 vinyl/dash, 0.52..0.68 painted/metal trim; never glossy!)
    rough = np.clip(0.86 - 0.22 * luma, 0.56, 0.88)
    rough_u8 = np.clip(np.rint(rough * 255.0), 0, 255).astype(np.uint8)

    # 3. Strictly B3D-bounded dashboard/gauge emissive map (zero glow on headliner/doors/bare plastic!)
    emissive = np.zeros((h, w, 3), dtype=np.uint8)
    if layout.gauge_centers_tz:
        gt = [c[0] for c in layout.gauge_centers_tz]
        gz = [c[1] for c in layout.gauge_centers_tz]
        # Instrument cluster + adjacent center console switch/radio region
        t_lo = min(gt) - 0.18
        t_hi = max(gt) + 0.42
        z_lo = min(gz) - 0.34
        z_hi = max(gz) + 0.16
    else:
        t_lo, t_hi = -0.45, 0.65
        z_lo, z_hi = -1.35, -0.50

    p_x0, p_y0 = _tz_to_pano_px(t_lo, z_hi, layout, w, h)
    p_x1, p_y1 = _tz_to_pano_px(t_hi, z_lo, layout, w, h)
    ix0 = max(0, int(math.floor(min(p_x0, p_x1))))
    ix1 = min(w, int(math.ceil(max(p_x0, p_x1))))
    iy0 = max(0, int(math.floor(min(p_y0, p_y1))))
    iy1 = min(h, int(math.ceil(max(p_y0, p_y1))))

    if ix1 > ix0 + 8 and iy1 > iy0 + 8:
        roi_rgb = rgb[iy0:iy1, ix0:ix1]
        roi_luma = luma[iy0:iy1, ix0:ix1]
        roi_alpha = alpha_eroded[iy0:iy1, ix0:ix1]
        # Wide-aperture dark-dial background envelope (computed at 1/4 res for speed) so both
        # fine gauge numerals and wider lit bars stand out cleanly against dark dial faces,
        # while uniform light-colored trim stays completely dark!
        rh, rw = roi_luma.shape
        ds_w = max(8, rw // 4)
        ds_h = max(8, rh // 4)
        roi_ds = Image.fromarray(np.clip(roi_luma * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
            (ds_w, ds_h), Image.Resampling.BILINEAR
        )
        # MinFilter + GaussianBlur captures the surrounding dark dial face behind bright markings
        roi_bg_img = roi_ds.filter(ImageFilter.MinFilter(size=9)).filter(
            ImageFilter.GaussianBlur(radius=max(8.0, ds_w / 14.0))
        ).resize((rw, rh), Image.Resampling.BILINEAR)
        roi_bg = np.asarray(roi_bg_img, dtype=np.float32) / 255.0
        contrast = roi_luma - roi_bg
        c_max = np.max(roi_rgb, axis=2)
        c_min = np.min(roi_rgb, axis=2)
        sat = (c_max - c_min) / np.maximum(c_max, 1e-4)

        # Bright dial markings / numbers on dark dial faces (rejects uniform bright trim panels!)
        dial_mark = (
            np.clip((contrast - 0.12) / 0.24, 0.0, 1.0)
            * np.clip((0.46 - roi_bg) / 0.18, 0.0, 1.0)
            * np.clip((roi_luma - 0.26) / 0.24, 0.0, 1.0)
        )
        # Colored telltale lamps / green or red switch indicators
        led_mark = (
            np.clip((sat - 0.38) / 0.28, 0.0, 1.0)
            * np.clip((contrast - 0.06) / 0.16, 0.0, 1.0)
            * np.clip((roi_luma - 0.16) / 0.18, 0.0, 1.0)
        )
        em_mask = np.maximum(dial_mark, led_mark) * roi_alpha
        # Warm retro amber-green glow for neutral white dial markings, preserving native hue on LEDs
        warm_tint = np.array([1.0, 0.90, 0.62], dtype=np.float32)
        led_mix = np.clip(led_mark / np.maximum(em_mask, 1e-4), 0.0, 1.0)[:, :, None]
        em_col = roi_rgb * (warm_tint * (1.0 - led_mix) + np.ones(3, dtype=np.float32) * led_mix)
        em_roi = np.clip(em_col * em_mask[:, :, None], 0.0, 1.0)
        emissive[iy0:iy1, ix0:ix1] = np.clip(np.rint(em_roi * 255.0), 0, 255).astype(np.uint8)

    return normal_xyz, rough_u8, emissive


def _normal_jacobian_2x2(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q0: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> np.ndarray:
    """Computes the 2x2 orthonormalized Jacobian transforming panorama tangent `(nx, ny)` into
    tile UV tangent space (handles 90-degree-rotated UV islands like `CabZil_14` A-pillar!)."""
    # P = [[p1 - p0], [p2 - p0]] in pano pixel space; Q = [[q1 - q0], [q2 - q0]] in tile UV space
    dp = np.array([[p1[0] - p0[0], p2[0] - p0[0]], [p1[1] - p0[1], p2[1] - p0[1]]], dtype=np.float64)
    dq = np.array([[q1[0] - q0[0], q2[0] - q0[0]], [q1[1] - q0[1], q2[1] - q0[1]]], dtype=np.float64)
    det_p = float(np.linalg.det(dp))
    if abs(det_p) < 1e-8:
        return np.eye(2, dtype=np.float32)
    j = dq @ np.linalg.inv(dp)
    # Polar decomposition (closest orthogonal matrix via SVD) so scale anisotropy never skews normals
    u_svd, _, vt_svd = np.linalg.svd(j)
    rot = u_svd @ vt_svd
    return rot.astype(np.float32)


def slice_tiles_from_panorama(
    layout: CabinLayout,
    pano_hd: np.ndarray,
    normal_xyz: np.ndarray,
    rough_u8: np.ndarray,
    emissive_u8: np.ndarray,
    out_dir: Path,
    scale: int = 4,
) -> Dict[str, List[Path]]:
    """Barycentrically slices the HD panorama + PBR sidecars back into `COMMON/txr/<stem>*.png`,
    preserving every non-cylinder UV island (needles, steering wheels) via direct 4x upscale."""
    pano_h, pano_w = pano_hd.shape[:2]
    pano_f = dilate_transparent_rgb(pano_hd, passes=4).astype(np.float32)
    rough_f = rough_u8[:, :, None].astype(np.float32)
    em_f = emissive_u8.astype(np.float32)

    written: Dict[str, List[Path]] = {}

    # Group cylinder triangles by texture stem
    tris_by_stem: Dict[str, List[CylTriangle]] = {}
    for tri in layout.triangles:
        tris_by_stem.setdefault(tri.tex_stem, []).append(tri)

    for stem, tile in sorted(layout.tiles.items()):
        dst_w = tile.width * scale
        dst_h = tile.height * scale

        is_rule = stem in layout.rule_stems or "rule" in stem.lower()

        # Direct 4x upscale fallback for ALL non-cylinder texels (needles in CabZil_14, *Rule, etc.)
        direct_hd = _enhance_rgb_4x(
            tile.rgba, scale=scale, add_grain=(not tile.has_alpha or is_rule),
            seed=2001 + (sum(ord(c) for c in stem) & 0xFFFF),
        )
        out_rgba = direct_hd.copy()
        out_normal = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)
        out_normal[:, :, 0] = 128
        out_normal[:, :, 1] = 128
        out_normal[:, :, 2] = 255
        out_rough = np.full((dst_h, dst_w), 205, dtype=np.uint8)
        out_em = np.zeros((dst_h, dst_w, 3), dtype=np.uint8)

        # Give non-cylinder gauge needle UV boxes (e.g., ZilSpeed/Tacho/FuelArrow in CabZil_14)
        # a subtle crisp emissive highlight so needles stay visible over backlit dials at night!
        if stem in layout.non_cyl_uv_boxes and not is_rule:
            for u0, v0, u1, v1 in layout.non_cyl_uv_boxes[stem]:
                x0 = max(0, int(math.floor(u0 * dst_w)) - 2)
                x1 = min(dst_w, int(math.ceil(u1 * dst_w)) + 2)
                y0 = max(0, int(math.floor(v0 * dst_h)) - 2)
                y1 = min(dst_h, int(math.ceil(v1 * dst_h)) + 2)
                if x1 > x0 and y1 > y0:
                    sub = direct_hd[y0:y1, x0:x1]
                    a_mask = (sub[:, :, 3] > 64).astype(np.float32)[:, :, None]
                    out_em[y0:y1, x0:x1] = np.clip(
                        np.rint(sub[:, :, :3].astype(np.float32) * 0.85 * a_mask), 0, 255
                    ).astype(np.uint8)

        cyl_tris = tris_by_stem.get(stem, [])
        if cyl_tris:
            acc_rgba = np.zeros((dst_h, dst_w, 4), dtype=np.float32)
            acc_norm = np.zeros((dst_h, dst_w, 3), dtype=np.float32)
            acc_rough = np.zeros((dst_h, dst_w), dtype=np.float32)
            acc_em = np.zeros((dst_h, dst_w, 3), dtype=np.float32)
            acc_w = np.zeros((dst_h, dst_w), dtype=np.float32)

            for tri in cyl_tris:
                q0 = (tri.uv[0][0] * dst_w, tri.uv[0][1] * dst_h)
                q1 = (tri.uv[1][0] * dst_w, tri.uv[1][1] * dst_h)
                q2 = (tri.uv[2][0] * dst_w, tri.uv[2][1] * dst_h)
                p0 = _tz_to_pano_px(tri.tz[0][0], tri.tz[0][1], layout, pano_w, pano_h)
                p1 = _tz_to_pano_px(tri.tz[1][0], tri.tz[1][1], layout, pano_w, pano_h)
                p2 = _tz_to_pano_px(tri.tz[2][0], tri.tz[2][1], layout, pano_w, pano_h)
                res = _rasterize_tri_barycentric(dst_w, dst_h, q0, q1, q2, pad_px=1)
                if res is None:
                    continue
                py, px, w0, w1, w2 = res
                sx = w0 * p0[0] + w1 * p1[0] + w2 * p2[0] - 0.5
                sy = w0 * p0[1] + w1 * p1[1] + w2 * p2[1] - 0.5

                s_rgba = _bilinear_sample(pano_f, sx, sy)
                s_norm = _bilinear_sample(normal_xyz, sx, sy)
                # Rotate tangent-space (nx, ny) through exact 2x2 Jacobian (handles 90-deg islands!)
                # and negate green for OpenGL `+Y` (`-dP/dv`) expected by `common_cotangent.wgsl`.
                rot2 = _normal_jacobian_2x2(p0, p1, p2, q0, q1, q2)
                nxy_rot = s_norm[:, :2] @ rot2.T
                nz = np.maximum(s_norm[:, 2], 0.2)
                n_vec = np.stack([nxy_rot[:, 0], -nxy_rot[:, 1], nz], axis=-1)
                n_vec /= np.maximum(np.linalg.norm(n_vec, axis=1, keepdims=True), 1e-5)

                s_rough = _bilinear_sample(rough_f, sx, sy)[:, 0]
                s_em = _bilinear_sample(em_f, sx, sy)

                acc_rgba[py, px] += s_rgba
                acc_norm[py, px] += n_vec
                acc_rough[py, px] += s_rough
                acc_em[py, px] += s_em
                acc_w[py, px] += 1.0

            cov = acc_w > 0.0
            if np.any(cov):
                inv_w = 1.0 / acc_w[cov]
                out_rgba[cov] = np.clip(np.rint(acc_rgba[cov] * inv_w[:, None]), 0, 255).astype(np.uint8)
                n_avg = acc_norm[cov] * inv_w[:, None]
                n_avg /= np.maximum(np.linalg.norm(n_avg, axis=1, keepdims=True), 1e-5)
                out_normal[cov] = np.clip(np.rint((n_avg * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
                out_rough[cov] = np.clip(np.rint(acc_rough[cov] * inv_w), 0, 255).astype(np.uint8)
                out_em[cov] = np.clip(np.rint(acc_em[cov] * inv_w[:, None]), 0, 255).astype(np.uint8)

        # Preserve exact opaque vs cutout-alpha contract of retail tiles (so CabZil_03/04/05 keep mips!)
        if not tile.has_alpha:
            out_rgba[:, :, 3] = 255
        else:
            out_rgba = dilate_transparent_rgb(out_rgba, passes=4)

        base_path = out_dir / "COMMON" / f"{stem}.png"
        base_path.parent.mkdir(parents=True, exist_ok=True)
        files_for_stem: List[Path] = []

        if tile.has_alpha:
            Image.fromarray(out_rgba, mode="RGBA").save(base_path, format="PNG")
        else:
            Image.fromarray(out_rgba[:, :, :3], mode="RGB").save(base_path, format="PNG")
        files_for_stem.append(base_path)

        norm_path = out_dir / "COMMON" / f"{stem}_normal.png"
        Image.fromarray(out_normal, mode="RGB").save(norm_path, format="PNG")
        files_for_stem.append(norm_path)

        rough_path = out_dir / "COMMON" / f"{stem}_roughness.png"
        Image.fromarray(out_rough, mode="L").save(rough_path, format="PNG")
        files_for_stem.append(rough_path)

        if int(out_em.max()) >= 8:
            em_path = out_dir / "COMMON" / f"{stem}_emissive.png"
            Image.fromarray(out_em, mode="RGB").save(em_path, format="PNG")
            files_for_stem.append(em_path)

        written[stem] = files_for_stem

    return written


def run_stitch(game_dir: Path, cabin_name: str, out_dir: Path, scale: int) -> None:
    layout = extract_cabin_layout(game_dir, cabin_name)
    pano_1x, _cov, (pw, ph) = stitch_panorama(layout, scale=1)
    pano_out = _enhance_rgb_4x(pano_1x, scale=scale, add_grain=False) if scale > 1 else pano_1x
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pano_out, mode="RGBA").save(out_dir / f"{cabin_name}_panorama.png")
    Image.fromarray(pano_out[:, :, 3], mode="L").save(out_dir / f"{cabin_name}_alpha.png")
    meta = {
        "cabin_name": layout.cabin_name,
        "cab_radius": layout.cab_radius,
        "theta_min": layout.theta_min,
        "theta_max": layout.theta_max,
        "z_min": layout.z_min,
        "z_max": layout.z_max,
        "pano_size": [int(pano_out.shape[1]), int(pano_out.shape[0])],
        "tile_count": len(layout.tiles),
        "triangle_count": len(layout.triangles),
    }
    (out_dir / f"{cabin_name}_manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(
        f"[stitch] {cabin_name}: tiles={len(layout.tiles)}, tris={len(layout.triangles)}, "
        f"pano={pano_out.shape[1]}x{pano_out.shape[0]} -> {out_dir}"
    )


def run_remaster(
    game_dir: Path, cabin_name: str, out_dir: Path, scale: int, panorama_override: Optional[Path] = None
) -> None:
    layout = extract_cabin_layout(game_dir, cabin_name)
    if panorama_override is not None:
        pano_hd = np.asarray(Image.open(panorama_override).convert("RGBA"), dtype=np.uint8)
        pano_hd = smooth_cutout_alpha(pano_hd, scale=scale)
    else:
        pano_1x, _cov, _ = stitch_panorama(layout, scale=1)
        pano_hd = _enhance_rgb_4x(
            pano_1x,
            scale=scale,
            add_grain=True,
            seed=2001 + sum(ord(c) for c in cabin_name),
            smooth_alpha=True,
        )
    normal_xyz, rough_u8, emissive_u8 = build_panorama_pbr_maps(pano_hd, layout)
    written = slice_tiles_from_panorama(
        layout, pano_hd, normal_xyz, rough_u8, emissive_u8, out_dir, scale=scale
    )
    total_files = sum(len(v) for v in written.values())
    em_tiles = [k for k, v in written.items() if any(p.name.endswith("_emissive.png") for p in v)]
    print(
        f"[remaster] {cabin_name}: {len(written)} tiles ({total_files} PNGs, "
        f"emissive={len(em_tiles)}: {', '.join(em_tiles)}) -> {out_dir}"
    )


def run_self_test() -> None:
    """Synthetic self-test verifying barycentric stitch/slice, 90-deg rotated UV island,
    Jacobian normal transform, and non-cylinder needle preservation in a temp directory."""
    # Build a synthetic 64x64 tile containing:
    # - bottom half (v=0.5..1.0): unrotated dash strip (u -> theta, v -> z) with bright dial mark
    # - top-left (u=0.0..0.5, v=0.0..0.4): 90-degree-rotated A-pillar (u -> z, v -> theta)
    # - top-right (u=0.6..0.9, v=0.05..0.35): non-cylinder red gauge needle island!
    src = np.zeros((64, 64, 4), dtype=np.uint8)
    # Unrotated dash (dark gray + white vertical tick in center)
    src[32:64, :, :3] = [40, 44, 48]
    src[32:64, :, 3] = 255
    src[42:54, 30:34, :3] = [230, 230, 230]
    # 90-deg rotated A-pillar (blue-gray with horizontal brightness ramp along u -> z!)
    for x in range(32):
        src[0:26, x, :3] = [30 + x * 4, 50, 90]
        src[0:26, x, 3] = 255
    # Non-cylinder red needle island
    src[6:22, 42:56, :3] = [230, 45, 25]
    src[6:22, 42:56, 3] = 255

    tile = TileSource(stem="txr/TestCab_14", width=64, height=64, has_alpha=True, rgba=src)
    # Two cylinder regions: dash (theta=-0.5..0.5, z=-1.0..0.0) + rotated pillar (theta=-0.9..-0.5, z=0.0..1.0)
    tris = [
        # Dash quad (unrotated)
        CylTriangle("txr/TestCab_14", ((-0.5, 0.0), (0.5, 0.0), (0.5, -1.0)), ((0.0, 0.5), (1.0, 0.5), (1.0, 1.0))),
        CylTriangle("txr/TestCab_14", ((-0.5, 0.0), (0.5, -1.0), (-0.5, -1.0)), ((0.0, 0.5), (1.0, 1.0), (0.0, 1.0))),
        # Rotated 90-deg pillar (u maps to z [0..1], v maps to theta [-0.9..-0.5])
        CylTriangle("txr/TestCab_14", ((-0.9, 0.0), (-0.9, 1.0), (-0.5, 1.0)), ((0.0, 0.0), (0.5, 0.0), (0.5, 0.4))),
        CylTriangle("txr/TestCab_14", ((-0.9, 0.0), (-0.5, 1.0), (-0.5, 0.0)), ((0.0, 0.0), (0.5, 0.4), (0.0, 0.4))),
    ]
    # Also include a `*_rul` steering wheel tile (matching Kamaz/Gazel/Volvo/etc. retail stems)
    # marked via `rule_stems` to verify it never gets an emissive mask.
    wheel_src = np.full((32, 32, 4), 120, dtype=np.uint8)
    wheel_src[:, :, 3] = 255
    wheel_tile = TileSource(stem="txr/kam_rul", width=32, height=32, has_alpha=True, rgba=wheel_src)
    layout = CabinLayout(
        cabin_name="TestCab",
        prefix="Test",
        cab_radius=1.75,
        theta_min=-0.9,
        theta_max=0.5,
        z_min=-1.0,
        z_max=1.0,
        triangles=tris,
        tiles={"txr/TestCab_14": tile, "txr/kam_rul": wheel_tile},
        non_cyl_uv_boxes={
            "txr/TestCab_14": [(42 / 64, 6 / 64, 56 / 64, 22 / 64)],
            "txr/kam_rul": [(0.0, 0.0, 1.0, 1.0)],
        },
        gauge_centers_tz=[(0.0, -0.5)],
        rule_stems={"txr/kam_rul"},
    )

    pano_1x, cov, _ = stitch_panorama(layout, scale=1)
    assert cov.sum() > 1000, "stitched panorama coverage too small"
    pano_hd = _enhance_rgb_4x(pano_1x, scale=4, add_grain=False)
    normal_xyz, rough_u8, emissive_u8 = build_panorama_pbr_maps(pano_hd, layout)

    # Verify 90-degree normal Jacobian transforms panorama +Y (vertical z gradient) to tile +X (u)
    p0 = _tz_to_pano_px(-0.9, 0.0, layout, pano_hd.shape[1], pano_hd.shape[0])
    p1 = _tz_to_pano_px(-0.9, 1.0, layout, pano_hd.shape[1], pano_hd.shape[0])
    p2 = _tz_to_pano_px(-0.5, 1.0, layout, pano_hd.shape[1], pano_hd.shape[0])
    rot = _normal_jacobian_2x2(p0, p1, p2, (0.0, 0.0), (128.0, 0.0), (128.0, 100.0))
    # Panorama -Y (increasing z) must map predominantly to tile +X (increasing u)!
    mapped = np.array([0.0, -1.0], dtype=np.float32) @ rot.T
    assert mapped[0] > 0.9, f"90-deg Jacobian failed to rotate tangent axis: {mapped}"

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        written = slice_tiles_from_panorama(
            layout, pano_hd, normal_xyz, rough_u8, emissive_u8, out_dir, scale=4
        )
        albedo_p = out_dir / "COMMON" / "txr" / "TestCab_14.png"
        norm_p = out_dir / "COMMON" / "txr" / "TestCab_14_normal.png"
        rough_p = out_dir / "COMMON" / "txr" / "TestCab_14_roughness.png"
        em_p = out_dir / "COMMON" / "txr" / "TestCab_14_emissive.png"
        wheel_em_p = out_dir / "COMMON" / "txr" / "kam_rul_emissive.png"
        assert albedo_p.is_file() and norm_p.is_file() and em_p.is_file(), f"missing outputs: {written}"
        assert not wheel_em_p.exists(), "steering wheel (`*_rul`) must never emit an emissive map"
        albedo = np.asarray(Image.open(albedo_p).convert("RGBA"))
        norm = np.asarray(Image.open(norm_p).convert("RGB"))
        rough = np.asarray(Image.open(rough_p).convert("L"))
        assert albedo.shape == (256, 256, 4)
        # 1. Non-cylinder red needle island must be preserved intact at 4x (x=168..224, y=24..88)
        needle_patch = albedo[36:76, 180:212]
        assert needle_patch[:, :, 0].mean() > 180 and needle_patch[:, :, 3].mean() > 240, (
            "non-cylinder needle island was corrupted!"
        )
        # 2. 90-degree rotated A-pillar gradient must increase left-to-right along u (x=16..112)
        pillar_l = albedo[24:80, 12:32, 0].mean()
        pillar_r = albedo[24:80, 96:116, 0].mean()
        assert pillar_r > pillar_l + 40, (
            f"90-deg rotated A-pillar gradient lost ({pillar_l:.1f} vs {pillar_r:.1f})"
        )
        # 3. Normal map uses OpenGL +Y convention (top edge of bright mark at y=166..170 has G > 128)
        top_edge_g = float(norm[164:172, 122:134, 1].max())
        bot_edge_g = float(norm[212:220, 122:134, 1].min())
        assert top_edge_g > 130 and bot_edge_g < 126, (
            f"normal green channel inverted (top_g={top_edge_g:.1f}, bot_g={bot_edge_g:.1f})"
        )
        # 4. Last row and column of the dash quad (x=255, y=255) are covered by panorama slice (not fallback 205)
        assert int(rough[255, 10]) != 205 and int(rough[200, 255]) != 205, (
            f"border row/col fell back to unstitched default ({rough[255, 10]}, {rough[200, 255]})"
        )
        # 5. Emissive map must illuminate the white dial mark AND needle while staying dark on pillar
        em = np.asarray(Image.open(em_p).convert("RGB"))
        assert em[180:204, 122:134].mean() > 30, "dial marking missing from emissive map"
        assert em[36:76, 180:212, 0].mean() > 100, "needle missing from emissive map"
        assert em[24:80, 12:96].mean() < 5, "non-gauge A-pillar leaked into emissive map"

    print("[OK] remaster_cab_tiles.py self-test passed (barycentric, 90-deg Jacobian, needle preservation, emissive mask).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Honest HD remaster pipeline for HT2 retail cylinder cabins.")
    parser.add_argument("command", nargs="?", default="remaster", choices=("remaster", "stitch", "slice"))
    parser.add_argument("--game-dir", type=Path, help="Path to retail HT2 game directory (containing COMMON/)")
    parser.add_argument("--cabin", default="ZilCab", help="Retail *Cab name (e.g., ZilCab, KamazCab) or 'all'")
    parser.add_argument("--out-dir", type=Path, help="Output directory (mod root for remaster/slice, work dir for stitch)")
    parser.add_argument("--panorama", type=Path, help="Edited RGBA panorama PNG for 'slice' command")
    parser.add_argument("--scale", type=int, default=4, help="Upscale factor (default: 4)")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic unit self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.game_dir or not args.out_dir:
        parser.error("--game-dir and --out-dir are required unless --self-test is set")

    if args.cabin.lower() == "all":
        _, roots = b3d.parse_b3d((args.game_dir / "COMMON" / "CABINES.B3D").read_bytes())
        cabins = _list_all_cab_names(roots)
    else:
        cabins = [args.cabin]

    for cab in cabins:
        if args.command == "stitch":
            run_stitch(args.game_dir, cab, args.out_dir, scale=args.scale)
        elif args.command == "slice":
            if not args.panorama:
                parser.error("'slice' requires --panorama <path>")
            run_remaster(args.game_dir, cab, args.out_dir, scale=args.scale, panorama_override=args.panorama)
        else:
            run_remaster(args.game_dir, cab, args.out_dir, scale=args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
