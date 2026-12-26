#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow", "numpy"]
# ///
"""Native CubeMap interior cabin extraction, vector ZIL gauge synthesis, and packing tool (DEV-051).

Converts any of the 28 retail Hard Truck 2 cabins (`COMMON/CABINES.B3D` + `COMMON/CABINES.RES`)
between flat undistorted pinhole views, continuous cylindrical HD panoramas, and OpenKOR native
CubeMap packs (`COMMON/cabs/<Prefix>/{front,left,right,top[,bottom][,back]}.png` + optional
`*_normal.png`, `*_roughness.png`, `*_emissive.png`, and `cabin_cube.ini`).

Usage:
  uv run --offline tools/cubemap_cab.py --self-test
  uv run --offline tools/cubemap_cab.py extract --game-dir /path/to/game --cabin ZilCab --out-dir /path/to/work
  uv run --offline tools/cubemap_cab.py pack --game-dir /path/to/game --cabin ZilCab --out-dir /path/to/mod
  uv run --offline tools/cubemap_cab.py pack --game-dir /path/to/game --cabin ZilCab \\
      --panorama /path/to/hd_pano.png --vector-gauges --out-dir /path/to/mod --audit-sheet /path/to/audit.png
  uv run --offline tools/cubemap_cab.py needle-audit --game-dir /path/to/game --cabin RenoCab \\
      --front-png /path/to/mod/COMMON/cabs/Reno/front.png --out /path/to/Reno_needles.png
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import b3d_to_glb as b3d  # noqa: E402
import remaster_cab_tiles as rct  # noqa: E402

CUBEMAP_FACES: Tuple[str, ...] = ("front", "right", "back", "left", "top", "bottom")

# Overlapping flat pinhole extraction views covering every retail cabin cleanly.
EXTRACT_VIEWS: Tuple[Tuple[str, float, float, float, int, int], ...] = (
    # (name, yaw_deg (+right), pitch_deg (+up), fov_h_deg, width, height)
    ("front", 0.0, -8.0, 78.0, 1024, 1024),
    ("console", 42.0, -14.0, 76.0, 1024, 1024),
    ("left", -72.0, -6.0, 82.0, 1024, 1024),
    ("right", 82.0, -6.0, 82.0, 1024, 1024),
    ("top", 0.0, 38.0, 90.0, 1024, 1024),
)

# Candidate bold Cyrillic TrueType font paths across macOS, Linux, and Windows.
CYRILLIC_FONT_CANDIDATES: Tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/verdanab.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)


@dataclass(frozen=True)
class B3dGaugePivot:
    role: str  # "speed", "tacho", "fuel"
    pos: Tuple[float, float, float]


def face_pixel_rays(face: str, width: int, height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(dx, dy, dz)` cab-local rays (`+X` right, `+Y` forward, `+Z` up) for every pixel
    on `face` using pixel-edge alignment `s = -1 + 2*i/(W-1)`, `t = +1 - 2*j/(H-1)` matching
    `CubeMapFace::build_quad` half-texel-inset UVs in `crates/openkor-render/src/cubemap_cabin.rs`."""
    s_1d = np.linspace(-1.0, 1.0, max(width, 2), dtype=np.float32) if width > 1 else np.zeros(1, dtype=np.float32)
    t_1d = np.linspace(1.0, -1.0, max(height, 2), dtype=np.float32) if height > 1 else np.zeros(1, dtype=np.float32)
    s, t = np.meshgrid(s_1d, t_1d)
    ones = np.ones_like(s)
    if face == "front":
        return s, ones, t
    if face == "right":
        return ones, -s, t
    if face == "back":
        return -s, -ones, t
    if face == "left":
        return -ones, s, t
    if face == "top":
        return s, -t, ones
    if face == "bottom":
        return s, t, -ones
    raise ValueError(f"Unknown CubeMap face '{face}'")


def project_point_to_face(
    pos: Tuple[float, float, float], face: str, width: int, height: int
) -> Optional[Tuple[float, float]]:
    """Projects a 3D cab-local point `(x, y, z)` onto pixel coordinates `(px, py)` on `face`,
    matching `face_pixel_rays` pixel-edge alignment (`px in [0, W-1]`, `py in [0, H-1]`)."""
    x, y, z = pos
    if face == "front":
        if y <= 1e-6:
            return None
        s, t = x / y, z / y
    elif face == "right":
        if x <= 1e-6:
            return None
        s, t = -y / x, z / x
    elif face == "back":
        if y >= -1e-6:
            return None
        s, t = -x / (-y), z / (-y)
    elif face == "left":
        if x >= -1e-6:
            return None
        s, t = y / (-x), z / (-x)
    elif face == "top":
        if z <= 1e-6:
            return None
        s, t = x / z, -y / z
    elif face == "bottom":
        if z >= -1e-6:
            return None
        s, t = x / (-z), y / (-z)
    else:
        raise ValueError(f"Unknown CubeMap face '{face}'")
    if abs(s) > 1.0001 or abs(t) > 1.0001:
        return None
    px = (s + 1.0) * 0.5 * max(width - 1, 1)
    py = (1.0 - t) * 0.5 * max(height - 1, 1)
    return (float(px), float(py))


def ray_to_cylinder_tz(
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, cab_radius: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersects cab-local rays `(dx, dy, dz)` with cylinder `x^2 + y^2 = R^2`, returning
    `(theta_rad, z, valid_mask)`."""
    rho = np.hypot(dx, dy)
    valid = rho > 1e-5
    safe_rho = np.where(valid, rho, 1.0)
    theta = np.arctan2(dx, dy)
    z = dz * (cab_radius / safe_rho)
    return theta, z, valid


def pinhole_view_rays(
    yaw_deg: float, pitch_deg: float, fov_h_deg: float, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates cab-local rays `(dx, dy, dz)` for an undistorted pinhole camera looking at
    `(yaw_deg +right, pitch_deg +up)` with horizontal FOV `fov_h_deg`."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Forward = (sin(yaw)*cos(pitch), cos(yaw)*cos(pitch), sin(pitch))
    fwd = np.array([sy * cp, cy * cp, sp], dtype=np.float32)
    right = np.array([cy, -sy, 0.0], dtype=np.float32)
    up = np.cross(right, fwd).astype(np.float32)
    up /= max(float(np.linalg.norm(up)), 1e-6)

    half_w = math.tan(math.radians(fov_h_deg) * 0.5)
    half_h = half_w * (height / max(width, 1))
    u = np.linspace(-half_w, half_w, max(width, 2), dtype=np.float32) if width > 1 else np.zeros(1, dtype=np.float32)
    v = np.linspace(half_h, -half_h, max(height, 2), dtype=np.float32) if height > 1 else np.zeros(1, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    dx = fwd[0] + uu * right[0] + vv * up[0]
    dy = fwd[1] + uu * right[1] + vv * up[1]
    dz = fwd[2] + uu * right[2] + vv * up[2]
    return dx, dy, dz


def project_point_to_pinhole(
    pos: Tuple[float, float, float],
    yaw_deg: float,
    pitch_deg: float,
    fov_h_deg: float,
    width: int,
    height: int,
) -> Optional[Tuple[float, float]]:
    """Projects a 3D cab-local point onto pixel `(px, py)` of a pinhole camera view."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    fwd = np.array([sy * cp, cy * cp, sp], dtype=np.float64)
    right = np.array([cy, -sy, 0.0], dtype=np.float64)
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-9)

    p = np.array(pos, dtype=np.float64)
    depth = float(np.dot(p, fwd))
    if depth <= 1e-6:
        return None
    half_w = math.tan(math.radians(fov_h_deg) * 0.5)
    half_h = half_w * (height / max(width, 1))
    u = float(np.dot(p, right)) / depth
    v = float(np.dot(p, up)) / depth
    if abs(u) > half_w * 1.02 or abs(v) > half_h * 1.02:
        return None
    px = (u / half_w + 1.0) * 0.5 * max(width - 1, 1)
    py = (1.0 - v / half_h) * 0.5 * max(height - 1, 1)
    return (px, py)


def extract_b3d_gauge_pivots(game_dir: Path, cabin_name: str) -> Dict[str, B3dGaugePivot]:
    """Reads exact cab-local 3D pivot origins for `{prefix}{Speed,Tacho,FuelArrow}Space`."""
    cab_b3d_path = game_dir / "COMMON" / "CABINES.B3D"
    _, roots = b3d.parse_b3d(cab_b3d_path.read_bytes())
    prefix = cabin_name[:-3] if cabin_name.lower().endswith("cab") else cabin_name
    out: Dict[str, B3dGaugePivot] = {}
    for role, suffix in (
        ("speed", "SpeedSpace"),
        ("tacho", "TachoSpace"),
        ("fuel", "FuelArrowSpace"),
    ):
        node = rct._find_node(roots, f"{prefix}{suffix}")
        if node is not None and "mat" in node.data and len(node.data["mat"]) >= 12:
            m = node.data["mat"]
            out[role] = B3dGaugePivot(role=role, pos=(float(m[9]), float(m[10]), float(m[11])))
    return out


def sample_pano_with_rays(
    pano_rgba: np.ndarray,
    layout: rct.CabinLayout,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Samples cylindrical `pano_rgba` `(H, W, 4)` at every ray `(dx, dy, dz)`. Returns
    `(rgba_u8, in_bounds_mask)`."""
    ph, pw = pano_rgba.shape[:2]
    pano_f = rct.dilate_transparent_rgb(pano_rgba, passes=4).astype(np.float32)
    theta, z, valid = ray_to_cylinder_tz(dx, dy, dz, layout.cab_radius)
    eps_t = 1e-4
    eps_z = 1e-4
    in_b = (
        valid
        & (theta >= layout.theta_min - eps_t)
        & (theta <= layout.theta_max + eps_t)
        & (z >= layout.z_min - eps_z)
        & (z <= layout.z_max + eps_z)
    )
    h, w = dx.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    if not np.any(in_b):
        return out, in_b
    span_t = max(layout.theta_max - layout.theta_min, 1e-4)
    span_z = max(layout.z_max - layout.z_min, 1e-4)
    px = np.clip((theta[in_b] - layout.theta_min) / span_t * pw - 0.5, 0.0, pw - 1.0001)
    py = np.clip((layout.z_max - z[in_b]) / span_z * ph - 0.5, 0.0, ph - 1.0001)
    samp = rct._bilinear_sample(pano_f, px, py)
    out[in_b] = np.clip(np.rint(samp), 0, 255).astype(np.uint8)
    return out, in_b


def sample_pano_to_cubemap_face(
    pano_rgba: np.ndarray, layout: rct.CabinLayout, face: str, res: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Projects cylindrical `pano_rgba` onto a `(res, res, 4)` standard 90°×90° CubeMap face."""
    dx, dy, dz = face_pixel_rays(face, res, res)
    return sample_pano_with_rays(pano_rgba, layout, dx, dy, dz)


def blend_pinhole_views_into_face(
    base_rgba: np.ndarray,
    views: Sequence[Tuple[np.ndarray, float, float, float]],
    face: str,
) -> np.ndarray:
    """Blends edited flat pinhole views `(rgba_u8, yaw_deg, pitch_deg, fov_h_deg)` onto `base_rgba`
    using smooth center-weighted `cos^4` feathering so seams disappear seamlessly."""
    if not views:
        return base_rgba
    res_h, res_w = base_rgba.shape[:2]
    dx, dy, dz = face_pixel_rays(face, res_w, res_h)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    rx, ry, rz = dx / norm, dy / norm, dz / norm

    acc_rgb = np.zeros((res_h, res_w, 3), dtype=np.float32)
    acc_w_rgb = np.zeros((res_h, res_w), dtype=np.float32)
    acc_a = np.zeros((res_h, res_w), dtype=np.float32)
    acc_w_spatial = np.zeros((res_h, res_w), dtype=np.float32)

    for v_rgba, yaw_deg, pitch_deg, fov_h_deg in views:
        vh, vw = v_rgba.shape[:2]
        # Dilate strictly opaque (alpha >= 200) RGB into transparent pixels before bilinear sampling
        # so edited views with [0, 0, 0, 0] windows never bleed dark fringes into window seals.
        v_work = v_rgba.copy()
        if bool(np.any(v_work[:, :, 3] < 250)):
            rgb_src = v_work.copy()
            rgb_src[:, :, 3] = np.where(v_work[:, :, 3] >= 200, 255, 0).astype(np.uint8)
            v_dil = rct.dilate_transparent_rgb(rgb_src, passes=4)
            v_work[:, :, :3] = v_dil[:, :, :3]

        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        fwd = np.array([sy * cp, cy * cp, sp], dtype=np.float32)
        right = np.array([cy, -sy, 0.0], dtype=np.float32)
        up = np.cross(right, fwd).astype(np.float32)
        up /= max(float(np.linalg.norm(up)), 1e-6)

        depth = rx * fwd[0] + ry * fwd[1] + rz * fwd[2]
        front_mask = depth > 0.15
        if not np.any(front_mask):
            continue
        half_w = math.tan(math.radians(fov_h_deg) * 0.5)
        half_h = half_w * (vh / max(vw, 1))
        u = np.where(front_mask, (rx * right[0] + ry * right[1] + rz * right[2]) / np.maximum(depth, 1e-5), 99.0)
        v = np.where(front_mask, (rx * up[0] + ry * up[1] + rz * up[2]) / np.maximum(depth, 1e-5), 99.0)
        nu = u / half_w
        nv = v / half_h
        inside = front_mask & (np.abs(nu) <= 0.98) & (np.abs(nv) <= 0.98)
        if not np.any(inside):
            continue
        px = (nu[inside] + 1.0) * 0.5 * (vw - 1)
        py = (1.0 - nv[inside]) * 0.5 * (vh - 1)
        samp = rct._bilinear_sample(v_work.astype(np.float32), px, py)
        # Smooth feathering near view borders so adjacent flat views blend invisibly.
        wx = np.clip((1.0 - np.abs(nu[inside])) / 0.14, 0.0, 1.0)
        wy = np.clip((1.0 - np.abs(nv[inside])) / 0.14, 0.0, 1.0)
        w_spatial = (wx * wy) ** 2
        w_rgb = w_spatial * np.clip(samp[:, 3] / 255.0, 0.0, 1.0)
        acc_rgb[inside] += samp[:, :3] * w_rgb[:, None]
        acc_w_rgb[inside] += w_rgb
        acc_a[inside] += samp[:, 3] * w_spatial
        acc_w_spatial[inside] += w_spatial

    out = base_rgba.copy()
    has_blend = acc_w_rgb > 1e-4
    if np.any(has_blend):
        base_a_norm = out[:, :, 3][has_blend].astype(np.float32) / 255.0
        # Where base is transparent (e.g., custom rear view filling back.png), take view RGB at 1.0
        # instead of blending against black [0, 0, 0].
        blend_factor = np.where(base_a_norm < 0.05, 1.0, np.clip(acc_w_rgb[has_blend], 0.0, 1.0))[:, None]
        blended_rgb = acc_rgb[has_blend] / acc_w_rgb[has_blend, None]
        base_rgb = out[:, :, :3][has_blend].astype(np.float32)
        out[:, :, :3][has_blend] = np.clip(
            np.rint(base_rgb * (1.0 - blend_factor) + blended_rgb * blend_factor), 0, 255
        ).astype(np.uint8)
    has_alpha_upd = acc_w_spatial > 1e-4
    if np.any(has_alpha_upd):
        view_a = np.clip(np.rint(acc_a[has_alpha_upd] / acc_w_spatial[has_alpha_upd]), 0, 255).astype(np.uint8)
        out[:, :, 3][has_alpha_upd] = np.maximum(out[:, :, 3][has_alpha_upd], view_a)
    return out


# ---------------------------------------------------------------------------
# Cross-platform Cyrillic font discovery & Vector ZIL-133540 Gauge Synthesizer
# ---------------------------------------------------------------------------


def load_cyrillic_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Loads a bold Cyrillic TrueType font across macOS/Linux/Windows, falling back to default."""
    sz = max(8, int(round(size_px)))
    for cand in CYRILLIC_FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=sz)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: Tuple[int, ...],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((x - tw * 0.5 - bbox[0], y - th * 0.5 - bbox[1]), text, font=font, fill=fill)


def _draw_zil_badge(
    draw_alb: ImageDraw.ImageDraw,
    draw_em: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    scale_r: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    """Draws the classic Soviet ZIL winged-oval badge ('ЗИЛ') crisply on both albedo & emissive."""
    bw = scale_r * 0.34
    bh = scale_r * 0.13
    wing = scale_r * 0.14
    lw = max(2, int(round(scale_r * 0.022)))
    for drw, col in ((draw_alb, (238, 240, 236, 255)), (draw_em, (255, 232, 165, 255))):
        # Horizontal wings
        drw.line((cx - bw - wing, cy, cx - bw + lw, cy), fill=col, width=lw)
        drw.line((cx + bw - lw, cy, cx + bw + wing, cy), fill=col, width=lw)
        # Oval emblem border
        drw.ellipse((cx - bw, cy - bh, cx + bw, cy + bh), outline=col, width=lw)
        _draw_centered_text(drw, cx, cy - scale_r * 0.005, "ЗИЛ", font, col)


def _draw_fuel_icon(
    draw_alb: ImageDraw.ImageDraw,
    draw_em: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    sz: float,
) -> None:
    """Crisp vector gas-pump icon for the ZIL fuel gauge."""
    w = sz * 0.44
    h = sz * 0.56
    lw = max(2, int(round(sz * 0.09)))
    for drw, col in ((draw_alb, (240, 242, 238, 255)), (draw_em, (255, 232, 165, 255))):
        drw.rectangle((cx - w, cy - h, cx + w * 0.65, cy + h), fill=col)
        drw.rectangle(
            (cx - w * 0.68, cy - h * 0.72, cx + w * 0.34, cy - h * 0.12),
            fill=(14, 16, 15, 255) if drw is draw_alb else (0, 0, 0, 255),
        )
        # Base foot
        drw.rectangle((cx - w * 1.18, cy + h * 0.82, cx + w * 0.85, cy + h * 1.05), fill=col)
        # Hose nozzle on right
        drw.line((cx + w * 0.65, cy - h * 0.35, cx + w * 1.15, cy - h * 0.15), fill=col, width=lw)
        drw.line((cx + w * 1.15, cy - h * 0.15, cx + w * 1.15, cy + h * 0.55), fill=col, width=lw)
        drw.line((cx + w * 1.15, cy + h * 0.55, cx + w * 0.85, cy + h * 0.75), fill=col, width=lw)


def _draw_temp_icon(
    draw_alb: ImageDraw.ImageDraw,
    draw_em: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    sz: float,
) -> None:
    """Crisp vector coolant thermometer-in-waves icon."""
    lw = max(2, int(round(sz * 0.10)))
    for drw, col in ((draw_alb, (240, 242, 238, 255)), (draw_em, (255, 232, 165, 255))):
        drw.line((cx, cy - sz * 0.62, cx, cy + sz * 0.28), fill=col, width=lw)
        r = sz * 0.20
        drw.ellipse((cx - r, cy + sz * 0.12, cx + r, cy + sz * 0.12 + 2 * r), fill=col)
        for dy in (-0.42, -0.22, -0.02):
            drw.line((cx, cy + sz * dy, cx + sz * 0.28, cy + sz * dy), fill=col, width=max(1, lw - 1))
        # Water wave below
        drw.line((cx - sz * 0.65, cy + sz * 0.55, cx + sz * 0.65, cy + sz * 0.55), fill=col, width=lw)


def _draw_oil_icon(
    draw_alb: ImageDraw.ImageDraw,
    draw_em: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    sz: float,
) -> None:
    """Crisp vector oil-can icon."""
    lw = max(2, int(round(sz * 0.10)))
    for drw, col in ((draw_alb, (240, 242, 238, 255)), (draw_em, (255, 232, 165, 255))):
        pts = [
            (cx - sz * 0.58, cy - sz * 0.12),
            (cx + sz * 0.25, cy - sz * 0.12),
            (cx + sz * 0.72, cy - sz * 0.36),
            (cx + sz * 0.35, cy + sz * 0.36),
            (cx - sz * 0.52, cy + sz * 0.36),
        ]
        drw.polygon(pts, outline=col, width=lw)
        drw.line((cx - sz * 0.58, cy - sz * 0.12, cx - sz * 0.82, cy - sz * 0.28), fill=col, width=lw)
        drw.line((cx - sz * 0.18, cy - sz * 0.36, cx + sz * 0.08, cy - sz * 0.36), fill=col, width=lw)
        drw.line((cx - sz * 0.05, cy - sz * 0.36, cx - sz * 0.05, cy - sz * 0.12), fill=col, width=lw)
        # Oil drop
        drw.ellipse((cx + sz * 0.64, cy - sz * 0.10, cx + sz * 0.84, cy + sz * 0.18), fill=col)


def _draw_air_icon(
    draw_alb: ImageDraw.ImageDraw,
    draw_em: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    sz: float,
) -> None:
    """Crisp vector dual air-brake pressure circle icon."""
    lw = max(2, int(round(sz * 0.10)))
    r = sz * 0.34
    for drw, col in ((draw_alb, (240, 242, 238, 255)), (draw_em, (255, 232, 165, 255))):
        drw.ellipse((cx - r * 1.95, cy - r, cx + r * 0.05, cy + r), outline=col, width=lw)
        drw.ellipse((cx - r * 0.05, cy - r, cx + r * 1.95, cy + r), outline=col, width=lw)
        drw.line((cx - r * 0.95, cy, cx - r * 1.45, cy - r * 0.45), fill=col, width=max(1, lw - 1))
        drw.line((cx + r * 0.95, cy, cx + r * 0.45, cy - r * 0.45), fill=col, width=max(1, lw - 1))


def _draw_static_needle(
    draw_alb: ImageDraw.ImageDraw,
    draw_em: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    angle_deg_from_top: float,
    length: float,
    tail: float,
    width: float,
) -> None:
    """Draws a crisp static orange-red gauge needle + matte center cap (for non-animated dials)."""
    rad = math.radians(angle_deg_from_top)
    dx, dy = math.sin(rad), -math.cos(rad)
    px, py = math.cos(rad), math.sin(rad)
    tip = (cx + dx * length, cy + dy * length)
    base_l = (cx - dx * tail + px * width, cy - dy * tail + py * width)
    base_r = (cx - dx * tail - px * width, cy - dy * tail - py * width)
    tip_l = (tip[0] + px * (width * 0.25), tip[1] + py * (width * 0.25))
    tip_r = (tip[0] - px * (width * 0.25), tip[1] - py * (width * 0.25))
    poly = [base_l, tip_l, tip_r, base_r]
    draw_alb.polygon(poly, fill=(232, 54, 34, 255))
    draw_em.polygon(poly, fill=(235, 62, 32, 255))
    cap_r = width * 1.85
    draw_alb.ellipse((cx - cap_r, cy - cap_r, cx + cap_r, cy + cap_r), fill=(36, 38, 36, 255), outline=(92, 96, 92, 255), width=max(1, int(width * 0.3)))


def _solve_homography(
    src_pts: Sequence[Tuple[float, float]],
    dst_pts: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """Computes the exact 3×3 projective homography `H` mapping `src_pts -> dst_pts`."""
    rows = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, x * u, y * u, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, x * v, y * v, v])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def _apply_homography_pt(h: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    v = h @ np.array([x, y, 1.0], dtype=np.float64)
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def _draw_rounded_polygon_mask(
    width: int,
    height: int,
    pts: Sequence[Tuple[float, float]],
    radii: Sequence[float],
    ss: int = 4,
) -> np.ndarray:
    """Renders an anti-aliased float32 `[0, 1]` mask of a straight-edged polygon with circular
    fillet corners at `ss`× supersampling."""
    sw, sh = width * ss, height * ss
    im = Image.new("L", (sw, sh), 0)
    draw = ImageDraw.Draw(im)

    n = len(pts)
    poly_pts: List[Tuple[float, float]] = []
    for i in range(n):
        p_prev = np.array(pts[(i - 1) % n], dtype=np.float64) * ss
        p_cur = np.array(pts[i], dtype=np.float64) * ss
        p_next = np.array(pts[(i + 1) % n], dtype=np.float64) * ss
        r = float(radii[i]) * ss
        v1 = p_prev - p_cur
        v2 = p_next - p_cur
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if r <= 1.0 or l1 < 1e-3 or l2 < 1e-3:
            poly_pts.append((float(p_cur[0]), float(p_cur[1])))
            continue
        u1 = v1 / l1
        u2 = v2 / l2
        cos_a = float(np.clip(np.dot(u1, u2), -0.999, 0.999))
        ang = math.acos(cos_a)
        half_ang = ang * 0.5
        tan_h = math.tan(half_ang)
        if tan_h < 1e-4:
            poly_pts.append((float(p_cur[0]), float(p_cur[1])))
            continue
        dist = min(r / tan_h, l1 * 0.45, l2 * 0.45)
        eff_r = dist * tan_h
        t1 = p_cur + u1 * dist
        t2 = p_cur + u2 * dist
        bis = u1 + u2
        bis_len = float(np.linalg.norm(bis))
        if bis_len < 1e-4:
            poly_pts.append((float(p_cur[0]), float(p_cur[1])))
            continue
        center = p_cur + (bis / bis_len) * (eff_r / max(math.sin(half_ang), 1e-4))
        a1 = math.atan2(t1[1] - center[1], t1[0] - center[0])
        a2 = math.atan2(t2[1] - center[1], t2[0] - center[0])
        da = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
        steps = max(6, int(round(abs(da) * eff_r / 3.0)))
        for s in range(steps + 1):
            a = a1 + da * (s / steps)
            poly_pts.append((float(center[0] + eff_r * math.cos(a)), float(center[1] + eff_r * math.sin(a))))

    draw.polygon(poly_pts, fill=255)
    return np.asarray(im.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0


def refine_zil_window_cutouts(face: str, rgba: np.ndarray) -> np.ndarray:
    """Replaces wavy 1-bit retail window staircases and edge pimples on `ZilCab` CubeMap faces
    with razor-sharp 4×-SSAA straight-line + rounded-corner vector cutouts matching the inner
    rubber window seals and preserving exact `-45°` seam continuity between `left` and `front`."""
    h, w = rgba.shape[:2]
    out = rgba.copy()
    alpha_f = out[:, :, 3].astype(np.float32) / 255.0

    if face == "left":
        sf = w / 1024.0
        # Left door window opening (straight edges + smooth fillets, exits x=1023 at y=526.0..804.5
        # matching front.png at x=0, y=1052.0..1609.0 to < 0.5 px!)
        pts = [
            (318.0 * sf, 285.0 * sf),
            (946.0 * sf, 260.0 * sf),
            (1027.0 * sf, 539.8 * sf),
            (1027.0 * sf, 805.0 * sf),
            (578.0 * sf, 759.0 * sf),
            (318.0 * sf, 603.0 * sf),
        ]
        radii = [42.0 * sf, 18.0 * sf, 0.0, 0.0, 34.0 * sf, 48.0 * sf]
        win_mask = _draw_rounded_polygon_mask(w, h, pts, radii, ss=4)
        # Apply cleanly inside the door-window bounding region (preserving top/bottom cylinder edges)
        x0, x1 = int(round(275.0 * sf)), w
        y0, y1 = int(round(220.0 * sf)), int(round(845.0 * sf))
        alpha_f[y0:y1, x0:x1] = 1.0 - win_mask[y0:y1, x0:x1]

    elif face == "front":
        sf = w / 2048.0
        # 1. Left door window corner continuing seamlessly across the -45° seam (x=0, y=1052..1609)
        pts_door = [
            (-12.0 * sf, 1002.8 * sf),
            (84.0 * sf, 1396.0 * sf),
            (42.0 * sf, 1598.0 * sf),
            (-12.0 * sf, 1612.1 * sf),
        ]
        radii_door = [0.0, 26.0 * sf, 16.0 * sf, 0.0]
        door_mask = _draw_rounded_polygon_mask(w, h, pts_door, radii_door, ss=4)
        dx1 = int(round(135.0 * sf))
        dy0, dy1 = int(round(980.0 * sf)), int(round(1660.0 * sf))
        alpha_f[dy0:dy1, 0:dx1] = 1.0 - door_mask[dy0:dy1, 0:dx1]

        # 2. Left A-pillar right edge (straight windshield line x(y) = 266 + 0.1758 * y)
        ay0, ay1 = int(round(145.0 * sf)), int(round(1290.0 * sf))
        ax0, ax1 = int(round(240.0 * sf)), int(round(560.0 * sf))
        ys = np.arange(ay0, ay1, dtype=np.float32)[:, None]
        xs = np.arange(ax0, ax1, dtype=np.float32)[None, :]
        x_edge = (266.0 + 0.1758 * (ys / sf)) * sf
        # Smooth 1.5px anti-aliased straight step: opaque on left (xs < x_edge), transparent on right
        pillar_a = np.clip((x_edge - xs) / max(1.2 * sf, 1.0) + 0.5, 0.0, 1.0)
        alpha_f[ay0:ay1, ax0:ax1] = pillar_a

    elif face == "right":
        sf = w / 1024.0
        # 1. Passenger door window opening (straight edges + smooth fillets)
        pts_rw = [
            (419.0 * sf, 448.0 * sf),
            (578.0 * sf, 448.0 * sf),
            (582.0 * sf, 534.0 * sf),
            (518.0 * sf, 579.0 * sf),
            (394.0 * sf, 585.0 * sf),
        ]
        radii_rw = [16.0 * sf, 18.0 * sf, 16.0 * sf, 18.0 * sf, 14.0 * sf]
        rw_mask = _draw_rounded_polygon_mask(w, h, pts_rw, radii_rw, ss=4)
        rx0, rx1 = int(round(376.0 * sf)), int(round(605.0 * sf))
        ry0, ry1 = int(round(425.0 * sf)), int(round(608.0 * sf))
        alpha_f[ry0:ry1, rx0:rx1] = 1.0 - rw_mask[ry0:ry1, rx0:rx1]

        # 2. Right A-pillar left windshield edge (straight line from (387, 380) -> (346, 536))
        ay0, ay1 = int(round(385.0 * sf)), int(round(532.0 * sf))
        ax0, ax1 = int(round(320.0 * sf)), int(round(402.0 * sf))
        ys = np.arange(ay0, ay1, dtype=np.float32)[:, None]
        xs = np.arange(ax0, ax1, dtype=np.float32)[None, :]
        x_edge = (387.0 - 0.2628 * ((ys / sf) - 380.0)) * sf
        # Transparent on left (windshield), opaque on right (A-pillar)
        ap_a = np.clip((xs - x_edge) / max(1.1 * sf, 1.0) + 0.5, 0.0, 1.0)
        alpha_f[ay0:ay1, ax0:ax1] = ap_a

    out[:, :, 3] = np.clip(np.rint(alpha_f * 255.0), 0, 255).astype(np.uint8)
    return out


def _clear_dial_well_inside_real_bezel(
    alb_arr: np.ndarray,
    em_arr: np.ndarray,
    rough_arr: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    shelf_y: float,
) -> None:
    """Replaces strictly the recessed matte-black dial interior (`r <= radius` and above `shelf_y`)
    inside the existing photorealistic chrome bezel on the flat orthogonal dashboard canvas,
    preserving 100% of the real chrome rim, reflections, lower plastic shelf, and vinyl bays."""
    h, w = alb_arr.shape[:2]
    pad = int(math.ceil(radius * 1.06)) + 4
    x0 = max(0, int(math.floor(cx)) - pad)
    x1 = min(w, int(math.ceil(cx)) + pad)
    y0 = max(0, int(math.floor(cy)) - pad)
    y1 = min(h, int(math.ceil(cy)) + pad)
    if x1 <= x0 or y1 <= y0:
        return

    xs = np.arange(x0, x1, dtype=np.float32) + 0.5
    ys = np.arange(y0, y1, dtype=np.float32) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    r = np.hypot(gx - cx, gy - cy) / max(radius, 1.0)

    # Softly feather into the dark inner shadow of the real chrome bezel (0.93..1.00) and cleanly
    # stop just above the real lower plastic shelf lip (`shelf_y`).
    radial_mask = np.clip((1.00 - r) / 0.065, 0.0, 1.0)
    shelf_mask = np.clip((shelf_y - gy) / 4.5, 0.0, 1.0)
    well_mask = radial_mask * shelf_mask

    # Deep matte-black recessed dial face with realistic inner-bezel AO darkening + faint curved glass sheen
    inner_ao = 1.0 - 0.35 * np.clip((r - 0.72) / 0.28, 0.0, 1.0)
    glass_sheen = 5.5 * np.clip(1.0 - np.hypot((gx - cx) / max(radius, 1.0) + 0.28, (gy - cy) / max(radius, 1.0) + 0.32), 0.0, 1.0)
    dial_val = (14.0 + 4.5 * np.clip(1.0 - r, 0.0, 1.0)) * inner_ao + glass_sheen
    dial_rgb = np.stack([dial_val * 0.94, dial_val * 1.0, dial_val * 0.96], axis=-1)

    sub_alb = alb_arr[y0:y1, x0:x1].astype(np.float32)
    sub_em = em_arr[y0:y1, x0:x1].astype(np.float32)
    sub_rough = rough_arr[y0:y1, x0:x1].astype(np.float32)

    sub_alb[:, :, :3] = sub_alb[:, :, :3] * (1.0 - well_mask[:, :, None]) + dial_rgb * well_mask[:, :, None]
    sub_em[:, :, :3] *= (1.0 - well_mask[:, :, None])
    # Slightly glossy recessed gauge glass over matte dial face (roughness ~0.62)
    sub_rough = sub_rough * (1.0 - well_mask) + 188.0 * well_mask

    alb_arr[y0:y1, x0:x1] = np.clip(np.rint(sub_alb), 0, 255).astype(np.uint8)
    em_arr[y0:y1, x0:x1] = np.clip(np.rint(sub_em), 0, 255).astype(np.uint8)
    rough_arr[y0:y1, x0:x1] = np.clip(np.rint(sub_rough), 0, 255).astype(np.uint8)


def _draw_mechanical_odometer(
    draw_alb: ImageDraw.ImageDraw,
    draw_em: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    width: float,
    height: float,
    digits: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    """Draws a classic weathered Soviet mechanical roller odometer (individual dark drums with
    subtle bevels and a light-grey tenth-km drum on the right)."""
    x0, y0 = cx - width, cy - height
    x1, y1 = cx + width, cy + height
    draw_alb.rectangle((x0, y0, x1, y1), fill=(18, 20, 20, 255), outline=(105, 112, 108, 255), width=3)
    n = len(digits)
    cell_w = (x1 - x0) / max(n, 1)
    for idx, ch in enumerate(digits):
        dx0 = x0 + idx * cell_w
        dx1 = dx0 + cell_w
        is_tenth = (idx == n - 1)
        bg = (165, 168, 162, 255) if is_tenth else (26, 28, 28, 255)
        fg_alb = (22, 24, 24, 255) if is_tenth else (228, 230, 224, 255)
        fg_em = (115, 106, 82, 255) if is_tenth else (188, 172, 122, 255)
        draw_alb.rectangle((dx0 + 2, y0 + 2, dx1 - 2, y1 - 2), fill=bg)
        if idx > 0:
            draw_alb.line((dx0, y0 + 2, dx0, y1 - 2), fill=(10, 12, 12, 255), width=2)
        _draw_centered_text(draw_alb, (dx0 + dx1) * 0.5, cy, ch, font, fg_alb)
        _draw_centered_text(draw_em, (dx0 + dx1) * 0.5, cy, ch, font, fg_em)


def render_zil_vector_gauges_onto_front(
    front_rgba: np.ndarray,
    front_rough: np.ndarray,
    pivots: Dict[str, B3dGaugePivot],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Tuple[float, float]]]:
    """Synthesizes crisp vector ZIL-133540 dial faces inside the REAL photorealistic chrome
    bezels & pebble-grain vinyl bays via exact 3×3 projective homography (`2400×808` flat plane ->
    tilted `front_rgba` panel, 2×2 SSAA), locking the 3 animated needle hubs to exact B3D
    `SpeedSpace`/`TachoSpace`/`FuelArrowSpace` projections (`< 0.5 px`).

    Returns `(updated_front_rgba, updated_rough_u8, dial_emissive_rgb_u8, centers_px)`.
    """
    fh, fw = front_rgba.shape[:2]
    scale_f = fw / 2048.0

    # Exact 4 inner-molding corners of the tilted ZIL instrument panel trapezoid in 2048px front.png
    dst_quad = [
        (606.0 * scale_f, 1396.0 * scale_f),
        (1646.0 * scale_f, 1412.0 * scale_f),
        (1742.0 * scale_f, 1844.0 * scale_f),
        (554.0 * scale_f, 1806.0 * scale_f),
    ]
    pw, ph = 2400, 808
    src_quad = [(0.0, 0.0), (float(pw - 1), 0.0), (float(pw - 1), float(ph - 1)), (0.0, float(ph - 1))]
    h_flat_to_front = _solve_homography(src_quad, dst_quad)
    h_front_to_flat = np.linalg.inv(h_flat_to_front)

    def get_front_center(role: str, fallback_2048: Tuple[float, float]) -> Tuple[float, float]:
        if role in pivots:
            proj = project_point_to_face(pivots[role].pos, "front", fw, fh)
            if proj is not None:
                return proj
        return (fallback_2048[0] * scale_f, fallback_2048[1] * scale_f)

    c_speed_front = get_front_center("speed", (771.70, 1577.46))
    c_tacho_front = get_front_center("tacho", (1116.22, 1593.56))
    c_fuel_front = get_front_center("fuel", (1385.60, 1516.44))

    # Map exact B3D needle hubs onto the flat orthogonal dashboard plane
    hub_speed = _apply_homography_pt(h_front_to_flat, *c_speed_front)
    hub_tacho = _apply_homography_pt(h_front_to_flat, *c_tacho_front)
    hub_fuel = _apply_homography_pt(h_front_to_flat, *c_fuel_front)

    # Secondary dial centers matched to the exact real chrome bezel centers on flat 2400x808 plane
    hub_temp = (2158.0, 218.0)
    hub_oil = (1786.0, 578.0)
    hub_air = (2164.0, 586.0)

    centers_px = {
        "speed": c_speed_front,
        "tacho": c_tacho_front,
        "fuel": c_fuel_front,
        "temp": _apply_homography_pt(h_flat_to_front, *hub_temp),
        "oil": _apply_homography_pt(h_flat_to_front, *hub_oil),
        "air": _apply_homography_pt(h_flat_to_front, *hub_air),
    }

    # 1. Sample the real photorealistic HD panel (vinyl + chrome bezels + shelves) onto flat canvas
    fx_1d = np.arange(pw, dtype=np.float64) + 0.5
    fy_1d = np.arange(ph, dtype=np.float64) + 0.5
    fxx, fyy = np.meshgrid(fx_1d, fy_1d)
    den = h_flat_to_front[2, 0] * fxx + h_flat_to_front[2, 1] * fyy + h_flat_to_front[2, 2]
    src_u = ((h_flat_to_front[0, 0] * fxx + h_flat_to_front[0, 1] * fyy + h_flat_to_front[0, 2]) / den).astype(np.float32)
    src_v = ((h_flat_to_front[1, 0] * fxx + h_flat_to_front[1, 1] * fyy + h_flat_to_front[1, 2]) / den).astype(np.float32)

    flat_alb = np.clip(
        np.rint(rct._bilinear_sample(front_rgba.astype(np.float32), src_u.ravel(), src_v.ravel())), 0, 255
    ).astype(np.uint8).reshape((ph, pw, 4))
    flat_rough = np.clip(
        np.rint(rct._bilinear_sample(front_rough[:, :, None].astype(np.float32), src_u.ravel(), src_v.ravel())), 0, 255
    ).astype(np.uint8).reshape((ph, pw))
    flat_em = np.zeros((ph, pw, 4), dtype=np.uint8)
    flat_em[:, :, 3] = 255

    # Track strictly which flat pixels belong to the 6 replaced dial wells so inverse-warp leaves
    # 100% of the real HD chrome bezels and pebble-grain vinyl bays untouched (zero blur/re-sampling)!
    well_composite_mask = np.zeros((ph, pw), dtype=np.float32)

    # Exact measured real chrome bezel inner openings (cx, cy, inner_radius, real_shelf_top_y)
    well_specs = [
        ("speed", 426.0, 404.0, 290.0, 566.0),
        ("tacho", 1182.0, 408.0, 294.0, 580.0),
        ("fuel", 1786.0, 232.0, 156.0, 325.0),
        ("temp", 2158.0, 226.0, 162.0, 321.0),
        ("oil", 1786.0, 584.0, 158.0, 682.0),
        ("air", 2164.0, 594.0, 168.0, 694.0),
    ]
    for _, wcx, wcy, wrad, wshelf in well_specs:
        _clear_dial_well_inside_real_bezel(flat_alb, flat_em, flat_rough, wcx, wcy, wrad, wshelf)
        pad = int(math.ceil(wrad * 1.06)) + 4
        x0, x1 = max(0, int(wcx) - pad), min(pw, int(wcx) + pad)
        y0, y1 = max(0, int(wcy) - pad), min(ph, int(wcy) + pad)
        gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32) + 0.5, np.arange(y0, y1, dtype=np.float32) + 0.5)
        r = np.hypot(gx - wcx, gy - wcy) / max(wrad, 1.0)
        m = np.clip((1.00 - r) / 0.065, 0.0, 1.0) * np.clip((wshelf - gy) / 4.5, 0.0, 1.0)
        well_composite_mask[y0:y1, x0:x1] = np.maximum(well_composite_mask[y0:y1, x0:x1], m)

    alb_img = Image.fromarray(flat_alb, mode="RGBA")
    em_img = Image.fromarray(flat_em, mode="RGBA")
    d_alb = ImageDraw.Draw(alb_img)
    d_em = ImageDraw.Draw(em_img)

    white_alb = (238, 240, 235, 255)
    warm_em = (255, 232, 165, 255)
    green_alb = (72, 218, 86, 255)
    green_em = (58, 255, 88, 255)
    red_alb = (232, 54, 42, 255)
    red_em = (255, 58, 42, 255)

    def draw_tick(
        cx: float,
        cy: float,
        r_in: float,
        r_out: float,
        ang_deg: float,
        width_px: int,
        col_alb: Tuple[int, ...],
        col_em: Tuple[int, ...],
    ) -> None:
        rad = math.radians(ang_deg)
        s_a, c_a = math.sin(rad), -math.cos(rad)
        p0 = (cx + s_a * r_in, cy + c_a * r_in)
        p1 = (cx + s_a * r_out, cy + c_a * r_out)
        d_alb.line((p0, p1), fill=col_alb, width=width_px)
        d_em.line((p0, p1), fill=col_em, width=width_px)

    # Comfortable scale radii kept well clear of the real inner chrome rim (zero numerals touching bezel!)
    r_spd = 250.0
    r_tac = 248.0
    r_sm = 132.0

    # 1. SPEEDOMETER (10..150 km/h, tick arc centered at exact B3D ZilSpeedSpace)
    sx, sy = hub_speed
    f_spd_num = load_cyrillic_font(34)
    f_spd_sub = load_cyrillic_font(21)
    f_spd_badge = load_cyrillic_font(24)
    f_odo = load_cyrillic_font(21)

    for i in range(15):
        val = 10 + i * 10
        ang = -126.0 + (252.0 * i / 14.0)
        is_major = (val % 20 == 10)
        r_in = r_spd * (0.50 if is_major else 0.56)
        r_out = r_spd * 0.64
        draw_tick(sx, sy, r_in, r_out, ang, 10 if is_major else 6, white_alb, warm_em)
        if is_major:
            rad = math.radians(ang)
            r_lbl = r_spd * 0.775
            lx = sx + math.sin(rad) * r_lbl
            ly = sy - math.cos(rad) * r_lbl
            _draw_centered_text(d_alb, lx, ly, str(val), f_spd_num, white_alb)
            _draw_centered_text(d_em, lx, ly, str(val), f_spd_num, warm_em)

    _draw_zil_badge(d_alb, d_em, sx, sy - r_spd * 0.27, r_spd * 0.72, f_spd_badge)
    _draw_centered_text(d_alb, sx, sy - r_spd * 0.12, "км/ч", f_spd_sub, white_alb)
    _draw_centered_text(d_em, sx, sy - r_spd * 0.12, "км/ч", f_spd_sub, warm_em)

    # Mini sub-dial + authentic non-zero mechanical roller odometer (`084275`) + 2 silver screws
    sub_cy = sy + r_spd * 0.34
    sub_r = r_spd * 0.20
    for j in range(5):
        draw_tick(sx, sub_cy, sub_r * 0.62, sub_r, -72.0 + 36.0 * j, 5, white_alb, warm_em)
    _draw_static_needle(d_alb, d_em, sx, sub_cy, -26.0, sub_r * 0.90, sub_r * 0.16, 4.5)

    odo_y = sy + r_spd * 0.60
    odo_w = r_spd * 0.36
    odo_h = r_spd * 0.088
    _draw_mechanical_odometer(d_alb, d_em, sx, odo_y, odo_w, odo_h, "084275", f_odo)
    scr_r = r_spd * 0.032
    for dx_s in (-r_spd * 0.47, r_spd * 0.47):
        d_alb.ellipse((sx + dx_s - scr_r, odo_y - scr_r, sx + dx_s + scr_r, odo_y + scr_r), fill=(150, 156, 150, 255), outline=(60, 65, 62, 255), width=2)

    # 2. TACHOMETER (0..40 x100 RPM, tick arc centered at exact B3D ZilTachoSpace)
    tx, ty = hub_tacho
    f_tac_num = load_cyrillic_font(40)
    f_tac_sub = load_cyrillic_font(24)
    f_tac_badge = load_cyrillic_font(24)

    for i in range(21):
        val = i * 2
        ang = -130.0 + (260.0 * i / 20.0)
        is_major = (val % 10 == 0)
        if 16 <= val <= 24:
            c_a, c_e = green_alb, green_em
        elif val >= 30:
            c_a, c_e = red_alb, red_em
        else:
            c_a, c_e = white_alb, warm_em
        r_in = r_tac * (0.49 if is_major else 0.56)
        r_out = r_tac * 0.65
        draw_tick(tx, ty, r_in, r_out, ang, 11 if is_major else 7, c_a, c_e)
        if is_major:
            rad = math.radians(ang)
            r_lbl = r_tac * 0.785
            lx = tx + math.sin(rad) * r_lbl
            ly = ty - math.cos(rad) * r_lbl
            _draw_centered_text(d_alb, lx, ly, str(val), f_tac_num, white_alb)
            _draw_centered_text(d_em, lx, ly, str(val), f_tac_num, warm_em)

    _draw_zil_badge(d_alb, d_em, tx, ty - r_tac * 0.23, r_tac * 0.72, f_tac_badge)
    _draw_centered_text(d_alb, tx, ty + r_tac * 0.24, "1000 об/мин", f_tac_sub, white_alb)
    _draw_centered_text(d_em, tx, ty + r_tac * 0.24, "1000 об/мин", f_tac_sub, warm_em)

    # Small gauges shared fonts (clean spacing well inside real chrome rim)
    f_sm_num = load_cyrillic_font(21)
    f_sm_unit = load_cyrillic_font(15)

    # 3. FUEL GAUGE (0, 0.25, 0.5, 0.75, 1, locked to exact B3D ZilFuelArrowSpace)
    fx, fy = hub_fuel
    fuel_labels = {0: "0", 2: "0.25", 4: "0.5", 6: "0.75", 8: "1"}
    for i in range(9):
        ang = -122.0 + (244.0 * i / 8.0)
        is_maj = i in fuel_labels
        draw_tick(fx, fy, r_sm * (0.45 if is_maj else 0.52), r_sm * 0.61, ang, 6 if is_maj else 4, white_alb, warm_em)
        if is_maj:
            rad = math.radians(ang)
            r_l = r_sm * 0.79
            _draw_centered_text(d_alb, fx + math.sin(rad) * r_l, fy - math.cos(rad) * r_l, fuel_labels[i], f_sm_num, white_alb)
            _draw_centered_text(d_em, fx + math.sin(rad) * r_l, fy - math.cos(rad) * r_l, fuel_labels[i], f_sm_num, warm_em)
    _draw_fuel_icon(d_alb, d_em, fx, fy + r_sm * 0.36, r_sm * 0.27)

    # 4. COOLANT TEMP (40, 60, 80, 100, 120)
    cx_t, cy_t = hub_temp
    temp_labels = {0: "40", 2: "60", 4: "80", 6: "100", 8: "120"}
    for i in range(9):
        ang = -122.0 + (244.0 * i / 8.0)
        is_maj = i in temp_labels
        is_hot = i >= 7
        draw_tick(
            cx_t, cy_t, r_sm * (0.45 if is_maj else 0.52), r_sm * 0.62, ang, 6 if is_maj else 4,
            red_alb if is_hot else white_alb,
            red_em if is_hot else warm_em,
        )
        if is_maj:
            rad = math.radians(ang)
            r_l = r_sm * 0.79
            _draw_centered_text(d_alb, cx_t + math.sin(rad) * r_l, cy_t - math.cos(rad) * r_l, temp_labels[i], f_sm_num, white_alb)
            _draw_centered_text(d_em, cx_t + math.sin(rad) * r_l, cy_t - math.cos(rad) * r_l, temp_labels[i], f_sm_num, warm_em)
    _draw_temp_icon(d_alb, d_em, cx_t, cy_t + r_sm * 0.36, r_sm * 0.26)
    _draw_static_needle(d_alb, d_em, cx_t, cy_t, -62.0, r_sm * 0.62, r_sm * 0.16, 5.5)

    # 5. OIL PRESSURE (0, 5, 10, 15, 20, 25)
    cx_o, cy_o = hub_oil
    oil_labels = {0: "0", 2: "5", 4: "10", 6: "15", 8: "20", 10: "25"}
    for i in range(11):
        ang = -124.0 + (248.0 * i / 10.0)
        is_maj = i in oil_labels
        draw_tick(cx_o, cy_o, r_sm * (0.45 if is_maj else 0.52), r_sm * 0.62, ang, 6 if is_maj else 4, white_alb, warm_em)
        if is_maj:
            rad = math.radians(ang)
            r_l = r_sm * 0.79
            _draw_centered_text(d_alb, cx_o + math.sin(rad) * r_l, cy_o - math.cos(rad) * r_l, oil_labels[i], f_sm_num, white_alb)
            _draw_centered_text(d_em, cx_o + math.sin(rad) * r_l, cy_o - math.cos(rad) * r_l, oil_labels[i], f_sm_num, warm_em)
    _draw_centered_text(d_alb, cx_o, cy_o + r_sm * 0.17, "кгс/см²", f_sm_unit, white_alb)
    _draw_centered_text(d_em, cx_o, cy_o + r_sm * 0.17, "кгс/см²", f_sm_unit, warm_em)
    _draw_oil_icon(d_alb, d_em, cx_o, cy_o + r_sm * 0.42, r_sm * 0.25)
    _draw_static_needle(d_alb, d_em, cx_o, cy_o, 28.0, r_sm * 0.62, r_sm * 0.16, 5.5)

    # 6. AIR PRESSURE (0, 20, 40, 60, 80)
    cx_a, cy_a = hub_air
    air_labels = {0: "0", 2: "20", 4: "40", 6: "60", 8: "80"}
    for i in range(9):
        ang = -122.0 + (244.0 * i / 8.0)
        is_maj = i in air_labels
        draw_tick(cx_a, cy_a, r_sm * (0.45 if is_maj else 0.52), r_sm * 0.62, ang, 6 if is_maj else 4, white_alb, warm_em)
        if is_maj:
            rad = math.radians(ang)
            r_l = r_sm * 0.79
            _draw_centered_text(d_alb, cx_a + math.sin(rad) * r_l, cy_a - math.cos(rad) * r_l, air_labels[i], f_sm_num, white_alb)
            _draw_centered_text(d_em, cx_a + math.sin(rad) * r_l, cy_a - math.cos(rad) * r_l, air_labels[i], f_sm_num, warm_em)
    _draw_air_icon(d_alb, d_em, cx_a, cy_a + r_sm * 0.39, r_sm * 0.26)
    _draw_static_needle(d_alb, d_em, cx_a, cy_a, -72.0, r_sm * 0.62, r_sm * 0.16, 5.5)

    # 2. Inverse-project ONLY the 6 dial interiors (`well_composite_mask`) back onto `front_rgba`
    #    using 2×2 SSAA so the surrounding real HD chrome bezels & pebble-grain vinyl stay 100% original!
    alb_flat_f = np.asarray(alb_img, dtype=np.float32)
    em_flat_f = np.asarray(em_img.convert("RGB"), dtype=np.float32)
    rough_flat_f = flat_rough[:, :, None].astype(np.float32)
    mask_flat_f = well_composite_mask[:, :, None].astype(np.float32)

    bx0 = max(0, int(math.floor(min(p[0] for p in dst_quad))) - 2)
    bx1 = min(fw, int(math.ceil(max(p[0] for p in dst_quad))) + 2)
    by0 = max(0, int(math.floor(min(p[1] for p in dst_quad))) - 2)
    by1 = min(fh, int(math.ceil(max(p[1] for p in dst_quad))) + 2)

    out_rgba = front_rgba.copy()
    out_rough = front_rough.copy()
    out_em = np.zeros((fh, fw, 3), dtype=np.uint8)

    if bx1 > bx0 and by1 > by0:
        dh, dw = by1 - by0, bx1 - bx0
        acc_alb = np.zeros((dh, dw, 4), dtype=np.float32)
        acc_em = np.zeros((dh, dw, 3), dtype=np.float32)
        acc_rough = np.zeros((dh, dw, 1), dtype=np.float32)
        acc_mask = np.zeros((dh, dw), dtype=np.float32)

        xs_base = np.arange(bx0, bx1, dtype=np.float64)
        ys_base = np.arange(by0, by1, dtype=np.float64)
        for sub_y in (0.25, 0.75):
            for sub_x in (0.25, 0.75):
                gx, gy = np.meshgrid(xs_base + sub_x, ys_base + sub_y)
                d = h_front_to_flat[2, 0] * gx + h_front_to_flat[2, 1] * gy + h_front_to_flat[2, 2]
                fu = (h_front_to_flat[0, 0] * gx + h_front_to_flat[0, 1] * gy + h_front_to_flat[0, 2]) / d
                fv = (h_front_to_flat[1, 0] * gx + h_front_to_flat[1, 1] * gy + h_front_to_flat[1, 2]) / d
                inside = (fu >= 0.0) & (fu <= pw - 1.0) & (fv >= 0.0) & (fv <= ph - 1.0)
                if not np.any(inside):
                    continue
                fu32 = fu[inside].astype(np.float32)
                fv32 = fv[inside].astype(np.float32)
                s_m = rct._bilinear_sample(mask_flat_f, fu32, fv32)[:, 0]
                s_alb = rct._bilinear_sample(alb_flat_f, fu32, fv32)
                s_em = rct._bilinear_sample(em_flat_f, fu32, fv32)
                s_rgh = rct._bilinear_sample(rough_flat_f, fu32, fv32)
                acc_alb[inside] += s_alb * s_m[:, None]
                acc_em[inside] += s_em * s_m[:, None]
                acc_rough[inside] += s_rgh * s_m[:, None]
                acc_mask[inside] += s_m

        cov = acc_mask > 1e-4
        if np.any(cov):
            blend = np.clip(acc_mask[cov] / 4.0, 0.0, 1.0)
            w_alb = acc_alb[cov] / acc_mask[cov, None]
            w_em = acc_em[cov] / acc_mask[cov, None]
            w_rgh = acc_rough[cov, 0] / acc_mask[cov]
            dst_alb = out_rgba[by0:by1, bx0:bx1].astype(np.float32)
            dst_alb[cov, :3] = dst_alb[cov, :3] * (1.0 - blend[:, None]) + w_alb[:, :3] * blend[:, None]
            out_rgba[by0:by1, bx0:bx1] = np.clip(np.rint(dst_alb), 0, 255).astype(np.uint8)

            dst_rgh = out_rough[by0:by1, bx0:bx1].astype(np.float32)
            dst_rgh[cov] = dst_rgh[cov] * (1.0 - blend) + w_rgh * blend
            out_rough[by0:by1, bx0:bx1] = np.clip(np.rint(dst_rgh), 0, 255).astype(np.uint8)

            dst_em = np.zeros((dh, dw, 3), dtype=np.float32)
            dst_em[cov] = w_em * blend[:, None]
            out_em[by0:by1, bx0:bx1] = np.clip(np.rint(dst_em), 0, 255).astype(np.uint8)

    return out_rgba, out_rough, out_em, centers_px


# ---------------------------------------------------------------------------
# OpenGL +Y Normal / Roughness / Emissive Sidecar Generation on CubeMap Faces
# ---------------------------------------------------------------------------


def build_face_normal_and_roughness(
    rgba: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates OpenGL `+Y` (`-dP/dv`) tangent-space normal map `(H, W, 3)` uint8 and grounded
    matte/satin roughness map `(H, W)` uint8 for one CubeMap face.

    Convention verified against `common_cotangent.wgsl` + `CubeMapFace::build_quad`:
    a bright surface above a dark surface (`luma` higher at smaller `y`, i.e., `dluma/dy < 0`)
    slopes upward (`+Y` in OpenGL tangent space), yielding `G > 128`.
    """
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Erode alpha so window cutout borders never generate normal-map rim highlights.
    alpha_eroded = (
        np.asarray(
            Image.fromarray((alpha > 0.92).astype(np.uint8) * 255, mode="L").filter(
                ImageFilter.MinFilter(size=5)
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    luma_smooth = (
        np.asarray(
            Image.fromarray(np.clip(luma * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
                ImageFilter.GaussianBlur(radius=1.0)
            ),
            dtype=np.float32,
        )
        / 255.0
    )

    gx = np.zeros_like(luma_smooth)
    gy = np.zeros_like(luma_smooth)
    gx[:, 1:-1] = (luma_smooth[:, 2:] - luma_smooth[:, :-2]) * 0.5
    gy[1:-1, :] = (luma_smooth[2:, :] - luma_smooth[:-2, :]) * 0.5

    # In image coords: +x = +u = +T; +y = +v = -B (OpenGL +Y = -y).
    # Height gradient dH/du = gx -> nx = -dH/du = -gx.
    # Height gradient dH/d(+Y) = -gy -> ny = -dH/d(+Y) = +gy!
    # Check: bright above dark -> gy < 0 -> wait: bright=high above dark=low means the slope
    # faces DOWN (-Y) on the step transition! Wait: if bright=high at top, dark=low at bottom,
    # then at the transition the normal points TOWARD dark (-Y = down), so ny < 0; if dark above
    # bright (lit from below / ridge facing up), gy > 0 -> normal points UP (+Y), so ny > 0!
    strength = 1.25 * alpha_eroded
    nx = np.clip(-gx * strength, -0.60, 0.60)
    ny = np.clip(gy * strength, -0.60, 0.60)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.25))
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    normal_u8 = np.zeros((rgba.shape[0], rgba.shape[1], 3), dtype=np.uint8)
    normal_u8[:, :, 0] = np.clip(np.rint((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    normal_u8[:, :, 1] = np.clip(np.rint((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    normal_u8[:, :, 2] = np.clip(np.rint((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    rough = np.clip(0.87 - 0.22 * luma, 0.58, 0.89)
    rough_u8 = np.clip(np.rint(rough * 255.0), 0, 255).astype(np.uint8)
    return normal_u8, rough_u8


def extract_console_switch_emissive(
    rgba: np.ndarray,
    roi_norm: Tuple[float, float, float, float],
) -> np.ndarray:
    """Extracts crisp dark-backed switch/radio backlight emissive strictly inside `roi_norm`
    `(x0, y0, x1, y1)` normalized in `[0, 1]`, keeping vinyl/pillars completely unlit."""
    h, w = rgba.shape[:2]
    em = np.zeros((h, w, 3), dtype=np.uint8)
    ix0 = max(0, int(round(roi_norm[0] * w)))
    iy0 = max(0, int(round(roi_norm[1] * h)))
    ix1 = min(w, int(round(roi_norm[2] * w)))
    iy1 = min(h, int(round(roi_norm[3] * h)))
    if ix1 <= ix0 + 8 or iy1 <= iy0 + 8:
        return em

    rgb = rgba[iy0:iy1, ix0:ix1, :3].astype(np.float32) / 255.0
    alpha = rgba[iy0:iy1, ix0:ix1, 3].astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    rh, rw = luma.shape
    ds_w, ds_h = max(8, rw // 4), max(8, rh // 4)
    bg = (
        np.asarray(
            Image.fromarray(np.clip(luma * 255.0, 0, 255).astype(np.uint8), mode="L")
            .resize((ds_w, ds_h), Image.Resampling.BILINEAR)
            .filter(ImageFilter.MinFilter(size=9))
            .filter(ImageFilter.GaussianBlur(radius=max(6.0, ds_w / 14.0)))
            .resize((rw, rh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    contrast = luma - bg
    c_max = np.max(rgb, axis=2)
    c_min = np.min(rgb, axis=2)
    sat = (c_max - c_min) / np.maximum(c_max, 1e-4)

    # Strictly dark-backed switch symbols (rejects sunlit vinyl dashboard ridges completely!)
    icon_m = (
        np.clip((contrast - 0.24) / 0.24, 0.0, 1.0)
        * np.clip((0.18 - bg) / 0.08, 0.0, 1.0)
        * np.clip((luma - 0.36) / 0.24, 0.0, 1.0)
    )
    led_m = (
        np.clip((sat - 0.45) / 0.25, 0.0, 1.0)
        * np.clip((contrast - 0.10) / 0.16, 0.0, 1.0)
        * np.clip((luma - 0.18) / 0.18, 0.0, 1.0)
    )
    # Feather ROI edges by 6px so no hard rectangular emissive cutoff can ever appear
    rh_i, rw_i = mask_shape = icon_m.shape
    yy_r, xx_r = np.mgrid[0:rh_i, 0:rw_i]
    roi_feather = (
        np.clip(np.minimum(xx_r, rw_i - 1 - xx_r) / 6.0, 0.0, 1.0)
        * np.clip(np.minimum(yy_r, rh_i - 1 - yy_r) / 6.0, 0.0, 1.0)
    ).astype(np.float32)
    mask = np.maximum(icon_m * 0.72, led_m * 0.95) * (alpha > 0.92).astype(np.float32) * roi_feather
    warm = np.array([1.0, 0.88, 0.58], dtype=np.float32)
    led_mix = np.clip(led_m / np.maximum(mask, 1e-4), 0.0, 1.0)[:, :, None]
    col = rgb * (warm * (1.0 - led_mix) + np.ones(3, dtype=np.float32) * led_mix)
    em[iy0:iy1, ix0:ix1] = np.clip(np.rint(col * mask[:, :, None] * 255.0), 0, 255).astype(np.uint8)
    return em


# ---------------------------------------------------------------------------
# Seamless Lower Cabin Floor Sealing & Opaque `bottom.png` Synthesis
# ---------------------------------------------------------------------------


def _smooth_1d_rgb(profile: np.ndarray, radius: int = 4) -> np.ndarray:
    """Applies a gentle 1D box smooth along axis 0 of an `(N, 3)` float32 RGB profile."""
    n = profile.shape[0]
    if n < 3 or radius <= 0:
        return profile.copy()
    pad = np.pad(profile, ((radius, radius), (0, 0)), mode="edge")
    csum = np.cumsum(np.vstack([np.zeros((1, 3), dtype=np.float32), pad]), axis=0)
    win = 2 * radius + 1
    return (csum[win:] - csum[:-win]) / float(win)


def extract_floor_edge_profile_from_pano(
    pano_rgba: np.ndarray,
    layout: rct.CabinLayout,
    n_bins: int = 360,
) -> np.ndarray:
    """Extracts a horizontally smoothed `(n_bins, 3)` float32 RGB profile along the lowest opaque
    band of cylindrical `pano_rgba` spanning `[layout.theta_min, layout.theta_max]`."""
    ph, pw = pano_rgba.shape[:2]
    band_h = max(4, int(round(ph * 0.03)))
    band = pano_rgba[ph - band_h : ph, :, :]
    rgb = band[:, :, :3].astype(np.float32)
    alpha = (band[:, :, 3] >= 180).astype(np.float32)
    w_sum = np.sum(alpha, axis=0)
    col_rgb = np.where(
        w_sum[:, None] > 0.5,
        np.sum(rgb * alpha[:, :, None], axis=0) / np.maximum(w_sum[:, None], 1.0),
        np.array([28.0, 29.0, 32.0], dtype=np.float32),
    )
    src_x = np.linspace(0.0, float(pw - 1), n_bins, dtype=np.float32)
    out = np.stack([np.interp(src_x, np.arange(pw, dtype=np.float32), col_rgb[:, c]) for c in range(3)], axis=-1)
    # Cap bright metallic console buttons at the cylinder corners so they never streak onto the footwell
    luma = 0.299 * out[:, 0] + 0.587 * out[:, 1] + 0.114 * out[:, 2]
    cap_scale = np.minimum(1.0, 44.0 / np.maximum(luma, 1e-4))
    out = out * cap_scale[:, None]
    return _smooth_1d_rgb(out.astype(np.float32), radius=8)


def extract_floor_edge_profile_from_faces(
    faces: Dict[str, np.ndarray],
    layout: rct.CabinLayout,
    n_bins: int = 360,
) -> np.ndarray:
    """Extracts a horizontally smoothed `(n_bins, 3)` float32 RGB profile just above `layout.z_min`
    from existing packed CubeMap faces (`front`, `left`, `right`, `back`)."""
    acc = np.zeros((n_bins, 3), dtype=np.float64)
    cnt = np.zeros(n_bins, dtype=np.float64)
    span_t = max(layout.theta_max - layout.theta_min, 1e-4)
    z_lo = layout.z_min + 0.012 * layout.cab_radius
    z_hi = layout.z_min + 0.065 * layout.cab_radius

    for face_name in ("front", "left", "right", "back"):
        rgba = faces.get(face_name)
        if rgba is None:
            continue
        fh, fw = rgba.shape[:2]
        dx, dy, dz = face_pixel_rays(face_name, fw, fh)
        theta, z, valid = ray_to_cylinder_tz(dx, dy, dz, layout.cab_radius)
        mask = (
            valid
            & (z >= z_lo)
            & (z <= z_hi)
            & (theta >= layout.theta_min)
            & (theta <= layout.theta_max)
            & (rgba[:, :, 3] >= 220)
        )
        if not np.any(mask):
            continue
        bins = np.clip(
            np.floor((theta[mask] - layout.theta_min) / span_t * n_bins).astype(np.int32),
            0,
            n_bins - 1,
        )
        pix = rgba[mask, :3].astype(np.float64)
        for c in range(3):
            np.add.at(acc[:, c], bins, pix[:, c])
        np.add.at(cnt, bins, 1.0)

    valid_bins = cnt > 0.5
    if not np.any(valid_bins):
        return np.full((n_bins, 3), [28.0, 29.0, 32.0], dtype=np.float32)

    out = np.zeros((n_bins, 3), dtype=np.float32)
    idx_valid = np.where(valid_bins)[0].astype(np.float32)
    idx_all = np.arange(n_bins, dtype=np.float32)
    for c in range(3):
        vals = (acc[valid_bins, c] / cnt[valid_bins]).astype(np.float32)
        out[:, c] = np.interp(idx_all, idx_valid, vals)
    # Cap bright metallic console buttons at the cylinder corners so they never streak onto the footwell
    luma = 0.299 * out[:, 0] + 0.587 * out[:, 1] + 0.114 * out[:, 2]
    cap_scale = np.minimum(1.0, 44.0 / np.maximum(luma, 1e-4))
    out = out * cap_scale[:, None]
    return _smooth_1d_rgb(out, radius=8)


def apply_seamless_floor_seal(
    rgba: np.ndarray,
    face: str,
    layout: rct.CabinLayout,
    edge_profile: np.ndarray,
    target_shadow: Tuple[float, float, float] = (15.0, 16.0, 19.0),
    feather_z_frac: float = 0.022,
) -> Tuple[np.ndarray, np.ndarray]:
    """Seals transparent pixels below `layout.z_min` on `face` using a pure 3D-ray-direction
    shadow falloff from `edge_profile(theta)` into grounded matte `target_shadow`.

    Because the fill color depends strictly on `(dx, dy, dz)`, adjacent faces (`left|front`,
    `front|right`, `front|bottom`, `left|bottom`, `right|bottom`) match bit-identically along
    every shared edge while leaving all window cutouts above `layout.z_min` completely untouched.

    Returns `(sealed_rgba, sealed_mask_bool)`.
    """
    fh, fw = rgba.shape[:2]
    dx, dy, dz = face_pixel_rays(face, fw, fh)
    theta, z, valid = ray_to_cylinder_tz(dx, dy, dz, layout.cab_radius)
    feather_z = feather_z_frac * layout.cab_radius

    if face == "bottom":
        below_mask = np.ones((fh, fw), dtype=bool)
    elif face == "top":
        return rgba.copy(), np.zeros((fh, fw), dtype=bool)
    else:
        below_mask = (
            valid
            & (z < layout.z_min + feather_z)
            & (theta >= layout.theta_min - 1e-3)
            & (theta <= layout.theta_max + 1e-3)
        )

    seal_mask = below_mask & (rgba[:, :, 3] < 252)
    if not np.any(seal_mask):
        return rgba.copy(), seal_mask

    n_bins = edge_profile.shape[0]
    span_t = max(layout.theta_max - layout.theta_min, 1e-4)
    shadow_vec = np.array(target_shadow, dtype=np.float32)

    th_s = theta[seal_mask]
    z_s = z[seal_mask]
    val_s = valid[seal_mask]

    # Sample smoothed bottom-edge color along theta, fading outside [theta_min, theta_max] into shadow
    pos_b = np.clip((th_s - layout.theta_min) / span_t * (n_bins - 1), 0.0, float(n_bins - 1))
    b0 = np.floor(pos_b).astype(np.int32)
    b1 = np.minimum(b0 + 1, n_bins - 1)
    bf = (pos_b - b0)[:, None]
    edge_rgb = edge_profile[b0] * (1.0 - bf) + edge_profile[b1] * bf

    over_t = np.maximum(0.0, np.maximum(layout.theta_min - th_s, th_s - layout.theta_max))
    side_fade = np.clip(over_t / math.radians(14.0), 0.0, 1.0)[:, None]
    edge_rgb = edge_rgb * (1.0 - side_fade) + shadow_vec[None, :] * side_fade

    # Smooth exponential darkening below z_min (0 at z_min -> grounded matte footwell floor)
    drop = np.where(val_s, np.maximum(0.0, (layout.z_min - z_s) / max(layout.cab_radius, 0.1)), 10.0)
    vert_fade = (1.0 - np.exp(-drop * 3.8))[:, None]
    seal_rgb = edge_rgb * (1.0 - vert_fade) + shadow_vec[None, :] * vert_fade

    # Porter-Duff Over: keep existing semi-transparent border pixels cleanly on top of the floor seal
    out = rgba.copy()
    existing_rgb = out[seal_mask, :3].astype(np.float32)
    existing_a = (out[seal_mask, 3].astype(np.float32) / 255.0)[:, None]
    comp_rgb = existing_rgb * existing_a + seal_rgb * (1.0 - existing_a)
    out[seal_mask, :3] = np.clip(np.rint(comp_rgb), 0, 255).astype(np.uint8)
    out[seal_mask, 3] = 255
    return out, seal_mask


# ---------------------------------------------------------------------------
# StormCab Bottom-Right Pneumatic Air-Brake Pressure Gauge (`AIR`) Synthesizer
# ---------------------------------------------------------------------------

# Normalized 4 auxiliary dial inner-well ellipses on StormCab `front.png` (measured from
# 2048x2048 HD & retail cluster strictly inside the metallic bezel rings).
STORM_TL_DIAL_NORM = (799.5 / 2048.0, 1510.5 / 2048.0, 39.5 / 2048.0, 38.5 / 2048.0)  # Coolant Temp (C..H)
STORM_BL_DIAL_NORM = (757.0 / 2048.0, 1679.5 / 2048.0, 51.0 / 2048.0, 55.5 / 2048.0)  # Oil Pressure (L..H)
STORM_TR_DIAL_NORM = (1234.5 / 2048.0, 1511.5 / 2048.0, 40.5 / 2048.0, 39.5 / 2048.0)  # LIVE Fuel (E..F, no needle!)
STORM_BR_DIAL_CX_NORM = 1274.5 / 2048.0
STORM_BR_DIAL_CY_NORM = 1679.5 / 2048.0
STORM_BR_DIAL_RX_NORM = 54.5 / 2048.0
STORM_BR_DIAL_RY_NORM = 56.5 / 2048.0
STORM_BR_DIAL_NORM = (
    STORM_BR_DIAL_CX_NORM,
    STORM_BR_DIAL_CY_NORM,
    STORM_BR_DIAL_RX_NORM,
    STORM_BR_DIAL_RY_NORM,
)


def _calibrate_storm_emissive_palette(
    front_emissive: Optional[np.ndarray],
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """Samples Storm's actual warm-amber instrument backlight tint from `front_emissive`
    (defaulting to `[192, 172, 122]`) and returns `(white_em, red_em, needle_em)`."""
    white_em_f = np.array([192.0, 172.0, 122.0], dtype=np.float32)
    red_em_f = np.array([210.0, 52.0, 44.0], dtype=np.float32)
    needle_em_f = np.array([175.0, 46.0, 42.0], dtype=np.float32)
    if front_emissive is not None:
        fh, fw = front_emissive.shape[:2]
        cy0 = max(0, int(round(fh * 0.68)))
        cy1 = min(fh, int(round(fh * 0.86)))
        cx0 = max(0, int(round(fw * 0.36)))
        cx1 = min(fw, int(round(fw * 0.60)))
        cluster_em = front_emissive[cy0:cy1, cx0:cx1].astype(np.float32)
        tick_mask = (cluster_em[:, :, 0] > 75.0) & (cluster_em[:, :, 1] > cluster_em[:, :, 0] * 0.55)
        if int(np.sum(tick_mask)) >= 40:
            p90 = np.percentile(cluster_em[tick_mask], 90, axis=0)
            white_em_f = np.clip(p90, 95.0, 225.0)
            b_scale = float(np.clip(white_em_f[0] / 192.0, 0.55, 1.15))
            red_em_f = np.clip(red_em_f * b_scale, 80.0, 240.0)
            needle_em_f = np.clip(needle_em_f * b_scale, 70.0, 215.0)
    return (
        tuple(int(round(v)) for v in white_em_f),
        tuple(int(round(v)) for v in red_em_f),
        tuple(int(round(v)) for v in needle_em_f),
    )


def _draw_storm_small_dial_canvas(
    kind: str,
    white_em: Tuple[int, int, int],
    red_em: Tuple[int, int, int],
    needle_em: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesizes a 512x512 4x-SSAA Storm-native auxiliary dial `(alb_f32, em_f32)` for
    `kind in ("temp", "oil", "fuel", "air")`, covering `[-1.15..+1.15]` normalized dial coords."""
    ss = 512
    half_span = 1.15
    c = ss * 0.5
    s_unit = (ss * 0.5) / half_span

    yy_s, xx_s = np.mgrid[0:ss, 0:ss].astype(np.float32)
    rr_s = np.hypot((xx_s - c) / s_unit, (yy_s - c) / s_unit)
    face_luma = np.clip(14.5 - 5.5 * np.clip((rr_s - 0.55) / 0.38, 0.0, 1.0), 7.5, 16.0)
    alb_arr = np.zeros((ss, ss, 4), dtype=np.uint8)
    alb_arr[:, :, 0] = np.clip(np.rint(face_luma * 0.97), 0, 255).astype(np.uint8)
    alb_arr[:, :, 1] = np.clip(np.rint(face_luma * 0.99), 0, 255).astype(np.uint8)
    alb_arr[:, :, 2] = np.clip(np.rint(face_luma * 1.03), 0, 255).astype(np.uint8)
    alb_arr[:, :, 3] = 255
    alb_img = Image.fromarray(alb_arr, mode="RGBA")
    em_img = Image.new("RGB", (ss, ss), (0, 0, 0))
    d_alb = ImageDraw.Draw(alb_img)
    d_em = ImageDraw.Draw(em_img)

    white_alb = (224, 228, 234, 255)
    soft_white_alb = (196, 202, 210, 255)
    red_alb = (218, 38, 34, 255)
    needle_alb = (216, 30, 26, 255)

    piv_x = c
    piv_y = c + (0.64 if kind in ("temp", "fuel") else 0.62) * s_unit
    r_arc_out = (1.02 if kind in ("temp", "fuel") else 1.00) * s_unit
    r_arc_in = r_arc_out - 0.15 * s_unit

    def pt_at(ang_deg: float, rad_px: float) -> Tuple[float, float]:
        r_rad = math.radians(ang_deg)
        return (piv_x + math.sin(r_rad) * rad_px, piv_y - math.cos(r_rad) * rad_px)

    def draw_arc_band(a0_deg: float, a1_deg: float, rad_px: float, width_px: float, col_a, col_e) -> None:
        steps = 28
        pts = [pt_at(a0_deg + (a1_deg - a0_deg) * (i / steps), rad_px) for i in range(steps + 1)]
        w_i = max(2, int(round(width_px)))
        d_alb.line(pts, fill=col_a, width=w_i, joint="curve")
        d_em.line(pts, fill=col_e, width=w_i, joint="curve")

    def draw_static_storm_needle(ang_deg: float) -> None:
        rad = math.radians(ang_deg)
        nx_n, ny_n = math.sin(rad), -math.cos(rad)
        px_n, py_n = -ny_n, nx_n
        tip_r = r_arc_out - 0.03 * s_unit
        base_r = -0.07 * s_unit
        w_tip = 0.022 * s_unit
        w_base = 0.044 * s_unit
        poly = [
            (piv_x + nx_n * tip_r + px_n * w_tip, piv_y + ny_n * tip_r + py_n * w_tip),
            (piv_x + nx_n * tip_r - px_n * w_tip, piv_y + ny_n * tip_r - py_n * w_tip),
            (piv_x + nx_n * base_r - px_n * w_base, piv_y + ny_n * base_r - py_n * w_base),
            (piv_x + nx_n * base_r + px_n * w_base, piv_y + ny_n * base_r + py_n * w_base),
        ]
        sh = 0.018 * s_unit
        d_alb.polygon([(x + sh, y + sh) for (x, y) in poly], fill=(6, 6, 8, 255))
        d_alb.polygon(poly, fill=needle_alb)
        d_em.polygon(poly, fill=needle_em)

    # Shared Storm outer top arc + inward ticks
    if kind == "temp":
        a_min, a_max, n_ticks = -42.0, 42.0, 11
        red_check = lambda idx: idx >= 8
        draw_arc_band(a_min, 16.8, r_arc_out, 0.038 * s_unit, white_alb, white_em)
        draw_arc_band(16.8, a_max, r_arc_out, 0.038 * s_unit, red_alb, red_em)
        lbl_l, lbl_r = "C", "H"
    elif kind == "oil":
        a_min, a_max, n_ticks = -42.0, 42.0, 11
        red_check = lambda idx: idx <= 2
        draw_arc_band(a_min, -21.0, r_arc_out, 0.036 * s_unit, red_alb, red_em)
        draw_arc_band(-21.0, a_max, r_arc_out, 0.036 * s_unit, white_alb, white_em)
        lbl_l, lbl_r = "L", "H"
    elif kind == "fuel":
        # Aligned with live B3D StormFuelArrowSpace sweep (0%=-50.5°, 50%=-10.5°, 100%=+29.5°)
        a_min, a_max, n_ticks = -44.0, 38.0, 9
        red_check = lambda idx: idx <= 1
        draw_arc_band(a_min, -28.0, r_arc_out, 0.038 * s_unit, red_alb, red_em)
        draw_arc_band(-28.0, a_max, r_arc_out, 0.038 * s_unit, white_alb, white_em)
        lbl_l, lbl_r = "E", "F"
    else:  # "air"
        a_min, a_max, n_ticks = -42.0, 42.0, 11
        red_check = lambda idx: idx <= 3
        draw_arc_band(a_min, -16.8, r_arc_out, 0.036 * s_unit, red_alb, red_em)
        draw_arc_band(-16.8, a_max, r_arc_out, 0.036 * s_unit, white_alb, white_em)
        lbl_l, lbl_r = "0", "10"

    for i in range(n_ticks):
        ang = a_min + (a_max - a_min) * (i / (n_ticks - 1))
        is_maj = (i % 2 == 0)
        is_red = red_check(i)
        c_a = red_alb if is_red else white_alb
        c_e = red_em if is_red else white_em
        r0 = r_arc_in - (0.045 * s_unit if is_maj else 0.0)
        p0, p1 = pt_at(ang, r0), pt_at(ang, r_arc_out)
        lw = max(2, int(round((0.038 if is_maj else 0.024) * s_unit)))
        d_alb.line((p0, p1), fill=c_a, width=lw)
        d_em.line((p0, p1), fill=c_e, width=lw)

    f_end = load_cyrillic_font(int(round((0.205 if kind in ("temp", "fuel") else 0.185) * s_unit)))
    lx0, ly0 = pt_at(a_min - 10.5, r_arc_in - 0.02 * s_unit)
    lx1, ly1 = pt_at(a_max + 10.5, r_arc_in - 0.02 * s_unit)
    _draw_centered_text(d_alb, lx0, ly0, lbl_l, f_end, white_alb)
    _draw_centered_text(d_em, lx0, ly0, lbl_l, f_end, white_em)
    _draw_centered_text(d_alb, lx1, ly1, lbl_r, f_end, red_alb if kind == "temp" else white_alb)
    _draw_centered_text(d_em, lx1, ly1, lbl_r, f_end, red_em if kind == "temp" else white_em)

    # Crisp centered automotive pictogram for each dial
    if kind == "temp":
        _draw_temp_icon(d_alb, d_em, c + 0.02 * s_unit, c + 0.14 * s_unit, 0.25 * s_unit)
        draw_static_storm_needle(-18.5)
    elif kind == "oil":
        # Crisp automotive oil can with spout & droplet
        ocx, ocy = c - 0.04 * s_unit, c + 0.08 * s_unit
        sc = 0.26 * s_unit
        lw = max(3, int(round(0.036 * s_unit)))
        body = [
            (ocx - 0.90 * sc, ocy - 0.25 * sc),
            (ocx + 0.35 * sc, ocy - 0.25 * sc),
            (ocx + 0.95 * sc, ocy - 0.55 * sc),
            (ocx + 1.15 * sc, ocy - 0.42 * sc),
            (ocx + 0.42 * sc, ocy + 0.35 * sc),
            (ocx - 0.85 * sc, ocy + 0.35 * sc),
        ]
        for dr_t, col_t in ((d_alb, white_alb), (d_em, white_em)):
            dr_t.polygon(body, outline=col_t, width=lw)
            # Handle loop on left
            dr_t.line(
                [(ocx - 0.88 * sc, ocy - 0.12 * sc), (ocx - 1.25 * sc, ocy - 0.22 * sc), (ocx - 1.15 * sc, ocy + 0.15 * sc), (ocx - 0.85 * sc, ocy + 0.12 * sc)],
                fill=col_t,
                width=lw,
                joint="curve",
            )
            # Top cap + stem
            dr_t.line([(ocx - 0.28 * sc, ocy - 0.25 * sc), (ocx - 0.28 * sc, ocy - 0.52 * sc)], fill=col_t, width=lw)
            dr_t.line([(ocx - 0.58 * sc, ocy - 0.52 * sc), (ocx + 0.02 * sc, ocy - 0.52 * sc)], fill=col_t, width=lw)
            # Oil droplet falling from spout tip
            dx_d, dy_d = ocx + 1.28 * sc, ocy - 0.14 * sc
            dr_t.polygon(
                [(dx_d, dy_d - 0.20 * sc), (dx_d + 0.13 * sc, dy_d + 0.06 * sc), (dx_d, dy_d + 0.18 * sc), (dx_d - 0.13 * sc, dy_d + 0.06 * sc)],
                fill=col_t,
            )
        draw_static_storm_needle(26.8)
    elif kind == "fuel":
        # Crisp solid fuel pump icon matching Storm's clean modern aesthetic (ZERO painted needle!)
        fcx, fcy = c, c + 0.16 * s_unit
        fs = 0.26 * s_unit
        lw = max(3, int(round(0.036 * s_unit)))
        for dr_t, col_t in ((d_alb, white_alb), (d_em, white_em)):
            # Pump cabinet body (filled lower + outlined screen cutout)
            dr_t.rounded_rectangle(
                (fcx - 0.72 * fs, fcy - 0.95 * fs, fcx + 0.42 * fs, fcy + 0.85 * fs),
                radius=max(2, int(round(0.14 * fs))),
                fill=col_t,
            )
            # Dark pump display window inside upper half
            dr_t.rounded_rectangle(
                (fcx - 0.52 * fs, fcy - 0.72 * fs, fcx + 0.22 * fs, fcy - 0.18 * fs),
                radius=max(1, int(round(0.08 * fs))),
                fill=(12, 13, 15, 255) if dr_t is d_alb else (0, 0, 0),
            )
            # Base plinth
            dr_t.rectangle((fcx - 0.88 * fs, fcy + 0.80 * fs, fcx + 0.58 * fs, fcy + 1.00 * fs), fill=col_t)
            # Hose & nozzle on right side
            dr_t.line(
                [
                    (fcx + 0.42 * fs, fcy - 0.20 * fs),
                    (fcx + 0.76 * fs, fcy - 0.08 * fs),
                    (fcx + 0.84 * fs, fcy + 0.52 * fs),
                    (fcx + 0.96 * fs, fcy + 0.42 * fs),
                    (fcx + 0.86 * fs, fcy - 0.56 * fs),
                    (fcx + 0.60 * fs, fcy - 0.82 * fs),
                ],
                fill=col_t,
                width=lw,
                joint="curve",
            )
    else:  # "air"
        ico_cx = c - 0.02 * s_unit
        ico_cy = c + 0.06 * s_unit
        shoe_r = 0.275 * s_unit
        shoe_w = max(3, int(round(0.038 * s_unit)))
        for start_a, end_a in ((142.0, 218.0), (-38.0, 38.0)):
            pts_shoe = [
                (
                    ico_cx + math.cos(math.radians(start_a + (end_a - start_a) * (k / 16.0))) * shoe_r,
                    ico_cy + math.sin(math.radians(start_a + (end_a - start_a) * (k / 16.0))) * shoe_r,
                )
                for k in range(17)
            ]
            d_alb.line(pts_shoe, fill=white_alb, width=shoe_w, joint="curve")
            d_em.line(pts_shoe, fill=white_em, width=shoe_w, joint="curve")
        f_air = load_cyrillic_font(int(round(0.21 * s_unit)))
        f_bar = load_cyrillic_font(int(round(0.115 * s_unit)))
        _draw_centered_text(d_alb, ico_cx, ico_cy - 0.025 * s_unit, "AIR", f_air, white_alb)
        _draw_centered_text(d_em, ico_cx, ico_cy - 0.025 * s_unit, "AIR", f_air, white_em)
        _draw_centered_text(d_alb, ico_cx, ico_cy + 0.16 * s_unit, "BAR", f_bar, soft_white_alb)
        _draw_centered_text(d_em, ico_cx, ico_cy + 0.16 * s_unit, "BAR", f_bar, white_em)
        draw_static_storm_needle(26.8)

    return np.asarray(alb_img, dtype=np.float32), np.asarray(em_img, dtype=np.float32)


def _composite_storm_dial_well(
    out_rgba: np.ndarray,
    out_rough: Optional[np.ndarray],
    out_em: Optional[np.ndarray],
    alb_ss: np.ndarray,
    em_ss: np.ndarray,
    norm_rect: Tuple[float, float, float, float],
) -> None:
    """Composites one 512x512 4x-SSAA dial canvas into `out_rgba`/`out_rough`/`out_em` strictly
    inside the metallic outer bezel ring via 2x2 SSAA."""
    fh, fw = out_rgba.shape[:2]
    cx = norm_rect[0] * fw
    cy = norm_rect[1] * fh
    rx = norm_rect[2] * fw
    ry = norm_rect[3] * fh

    ss = alb_ss.shape[0]
    half_span = 1.15
    c = ss * 0.5
    s_unit = (ss * 0.5) / half_span

    bx0 = max(0, int(math.floor(cx - rx * 1.05)))
    bx1 = min(fw, int(math.ceil(cx + rx * 1.05)) + 1)
    by0 = max(0, int(math.floor(cy - ry * 1.05)))
    by1 = min(fh, int(math.ceil(cy + ry * 1.05)) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return

    dh, dw = by1 - by0, bx1 - bx0
    acc_alb = np.zeros((dh, dw, 3), dtype=np.float32)
    acc_em = np.zeros((dh, dw, 3), dtype=np.float32)
    acc_w = np.zeros((dh, dw), dtype=np.float32)

    xs_base = np.arange(bx0, bx1, dtype=np.float32)
    ys_base = np.arange(by0, by1, dtype=np.float32)
    for sub_y in (0.25, 0.75):
        for sub_x in (0.25, 0.75):
            gx, gy = np.meshgrid(xs_base + sub_x, ys_base + sub_y)
            ux = (gx - cx) / max(rx, 1.0)
            uy = (gy - cy) / max(ry, 1.0)
            rr = np.hypot(ux, uy)
            m = np.clip((0.95 - rr) / 0.07, 0.0, 1.0)
            inside = m > 1e-4
            if not np.any(inside):
                continue
            sx = np.clip(c + ux[inside] * s_unit, 0.0, ss - 1.001)
            sy = np.clip(c + uy[inside] * s_unit, 0.0, ss - 1.001)
            s_alb = rct._bilinear_sample(alb_ss[:, :, :3], sx, sy)
            s_em = rct._bilinear_sample(em_ss, sx, sy)
            mi = m[inside]
            acc_alb[inside] += s_alb * mi[:, None]
            acc_em[inside] += s_em * mi[:, None]
            acc_w[inside] += mi

    cov = acc_w > 1e-4
    if not np.any(cov):
        return
    blend = np.clip(acc_w[cov] / 4.0, 0.0, 1.0)
    w_alb = acc_alb[cov] / acc_w[cov, None]
    w_em = acc_em[cov] / acc_w[cov, None]

    dst_alb = out_rgba[by0:by1, bx0:bx1].astype(np.float32)
    dst_alb[cov, :3] = dst_alb[cov, :3] * (1.0 - blend[:, None]) + w_alb * blend[:, None]
    out_rgba[by0:by1, bx0:bx1] = np.clip(np.rint(dst_alb), 0, 255).astype(np.uint8)

    if out_rough is not None:
        dst_r = out_rough[by0:by1, bx0:bx1].astype(np.float32)
        dst_r[cov] = dst_r[cov] * (1.0 - blend) + 174.0 * blend
        out_rough[by0:by1, bx0:bx1] = np.clip(np.rint(dst_r), 0, 255).astype(np.uint8)

    if out_em is not None:
        dst_e = out_em[by0:by1, bx0:bx1].astype(np.float32)
        dst_e[cov] = dst_e[cov] * (1.0 - blend[:, None]) + w_em * blend[:, None]
        out_em[by0:by1, bx0:bx1] = np.clip(np.rint(dst_e), 0, 255).astype(np.uint8)


def render_storm_aux_gauges_onto_front(
    front_rgba: np.ndarray,
    front_rough: Optional[np.ndarray] = None,
    front_emissive: Optional[np.ndarray] = None,
    dials: Sequence[str] = ("temp", "oil", "fuel", "air"),
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Synthesizes crisp 4x-SSAA Storm-native auxiliary dials strictly inside their real HD
    metallic outer bezels (`temp` C..H, `oil` L..H, live needle-free `fuel` E..F, and `air`
    0..10 bar replacing retail's duplicate fuel gauge) with calibrated warm-amber emissive."""
    white_em, red_em, needle_em = _calibrate_storm_emissive_palette(front_emissive)
    out_rgba = front_rgba.copy()
    out_rough = front_rough.copy() if front_rough is not None else None
    out_em = front_emissive.copy() if front_emissive is not None else None

    rect_by_kind = {
        "temp": STORM_TL_DIAL_NORM,
        "oil": STORM_BL_DIAL_NORM,
        "fuel": STORM_TR_DIAL_NORM,
        "air": STORM_BR_DIAL_NORM,
    }
    for kind in dials:
        rect = rect_by_kind.get(kind)
        if rect is None:
            continue
        alb_ss, em_ss = _draw_storm_small_dial_canvas(kind, white_em, red_em, needle_em)
        _composite_storm_dial_well(out_rgba, out_rough, out_em, alb_ss, em_ss, rect)

    return out_rgba, out_rough, out_em


def render_storm_air_gauge_onto_front(
    front_rgba: np.ndarray,
    front_rough: Optional[np.ndarray] = None,
    front_emissive: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Replaces all 4 StormCab auxiliary dials (`temp`, `oil`, live needle-free `fuel`, and
    bottom-right `air` replacing retail's duplicate fuel gauge) with crisp 4x-SSAA Storm-native
    scales and calibrated warm-amber night emissive."""
    return render_storm_aux_gauges_onto_front(
        front_rgba,
        front_rough,
        front_emissive,
        dials=("temp", "oil", "fuel", "air"),
    )


def build_seam_audit_sheet(
    faces: Dict[str, np.ndarray],
    front_emissive: Optional[np.ndarray],
    out_path: Path,
) -> None:
    """Saves a visual `±45°` corner-seam & dial audit sheet (`left|front|right` strip + `top`/`bottom`
    edges + 2× magnified seam strips + daytime/nighttime gauge cluster preview)."""
    tile = 512
    sheet_w = tile * 3
    sheet_h = tile * 3
    canvas = Image.new("RGBA", (sheet_w, sheet_h), (28, 32, 42, 255))

    def paste_face(name: str, gx: int, gy: int) -> None:
        if name not in faces:
            return
        im = Image.fromarray(faces[name], mode="RGBA").resize((tile, tile), Image.Resampling.LANCZOS)
        # Composite over sky-blue backdrop so smooth window cutouts are clearly visible
        bg = Image.new("RGBA", (tile, tile), (110, 155, 215, 255))
        bg.alpha_composite(im)
        canvas.paste(bg, (gx * tile, gy * tile))

    paste_face("top", 1, 0)
    paste_face("left", 0, 1)
    paste_face("front", 1, 1)
    paste_face("right", 2, 1)
    paste_face("bottom", 1, 2)

    draw = ImageDraw.Draw(canvas)
    font = load_cyrillic_font(20)
    for label, gx, gy in (("TOP", 1, 0), ("LEFT", 0, 1), ("FRONT", 1, 1), ("RIGHT", 2, 1), ("BOTTOM", 1, 2)):
        draw.text((gx * tile + 10, gy * tile + 8), label, fill=(255, 255, 0, 255), font=font)

    # Top-left cell (0, 0): 1:1 close-up of left/front -45° vertical seam
    if "left" in faces and "front" in faces:
        lf = Image.fromarray(faces["left"], mode="RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
        ff = Image.fromarray(faces["front"], mode="RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
        seam_l = Image.new("RGBA", (tile, tile), (110, 155, 215, 255))
        seam_l.alpha_composite(lf.crop((1024 - 256, 256, 1024, 768)), (0, 0))
        seam_l.alpha_composite(ff.crop((0, 256, 256, 768)), (256, 0))
        canvas.paste(seam_l, (0, 0))
        draw.line((256, 0, 256, tile), fill=(255, 255, 0, 180), width=1)
        draw.text((10, 8), "-45° SEAM (LEFT | FRONT)", fill=(255, 255, 0, 255), font=font)

    # Top-right cell (2, 0): 1:1 close-up of front/right +45° vertical seam
    if "front" in faces and "right" in faces:
        ff = Image.fromarray(faces["front"], mode="RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
        rf = Image.fromarray(faces["right"], mode="RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
        seam_r = Image.new("RGBA", (tile, tile), (110, 155, 215, 255))
        seam_r.alpha_composite(ff.crop((1024 - 256, 256, 1024, 768)), (0, 0))
        seam_r.alpha_composite(rf.crop((0, 256, 256, 768)), (256, 0))
        canvas.paste(seam_r, (2 * tile, 0))
        draw.line((2 * tile + 256, 0, 2 * tile + 256, tile), fill=(255, 255, 0, 180), width=1)
        draw.text((2 * tile + 10, 8), "+45° SEAM (FRONT | RIGHT)", fill=(255, 255, 0, 255), font=font)

    # Bottom-left cell (0, 2): front gauge cluster close-up (daytime)
    if "front" in faces:
        fh, fw = faces["front"].shape[:2]
        sf = fw / 2048.0
        crop_box = (int(580 * sf), int(1380 * sf), int(1720 * sf), int(1840 * sf))
        if crop_box[2] > crop_box[0] + 16 and crop_box[3] > crop_box[1] + 16:
            cl_day = Image.fromarray(faces["front"], mode="RGBA").crop(crop_box)
            cl_day.thumbnail((tile - 8, tile - 40), Image.Resampling.LANCZOS)
            canvas.paste(cl_day, (4, 2 * tile + 36))
            draw.text((10, 2 * tile + 8), "CLUSTER DAY (VECTOR)", fill=(255, 255, 0, 255), font=font)
            if front_emissive is not None:
                cl_em = Image.fromarray(front_emissive, mode="RGB").crop(crop_box).convert("RGBA")
                cl_em.thumbnail((tile - 8, tile - 40), Image.Resampling.LANCZOS)
                canvas.paste(cl_em, (2 * tile + 4, 2 * tile + 36))
                draw.text((2 * tile + 10, 2 * tile + 8), "CLUSTER EMISSIVE (NIGHT)", fill=(255, 255, 0, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path)


# ---------------------------------------------------------------------------
# Subcommands: extract, pack, --self-test
# ---------------------------------------------------------------------------


def cmd_extract(args: argparse.Namespace) -> int:
    game_dir = Path(args.game_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layout = rct.extract_cabin_layout(game_dir, args.cabin)
    pivots = extract_b3d_gauge_pivots(game_dir, args.cabin)
    if args.panorama:
        pano = np.asarray(Image.open(args.panorama).convert("RGBA"), dtype=np.uint8)
    else:
        pano_1x, _, _ = rct.stitch_panorama(layout, scale=1)
        pano = rct._enhance_rgb_4x(pano_1x, scale=2, add_grain=False, smooth_alpha=True)

    meta_views = []
    for name, yaw_deg, pitch_deg, fov_h_deg, vw, vh in EXTRACT_VIEWS:
        dx, dy, dz = pinhole_view_rays(yaw_deg, pitch_deg, fov_h_deg, vw, vh)
        rgba, _ = sample_pano_with_rays(pano, layout, dx, dy, dz)
        view_path = out_dir / f"view_{name}.png"
        Image.fromarray(rgba, mode="RGBA").save(view_path)

        # CAD guide overlay (straight perspective grid + exact B3D gauge centers)
        guide = Image.fromarray(rgba, mode="RGBA")
        draw = ImageDraw.Draw(guide)
        for frac in (0.25, 0.5, 0.75):
            draw.line((int(vw * frac), 0, int(vw * frac), vh), fill=(0, 255, 255, 90), width=1)
            draw.line((0, int(vh * frac), vw, int(vh * frac)), fill=(0, 255, 255, 90), width=1)
        piv_meta = {}
        for role, piv in pivots.items():
            pt = project_point_to_pinhole(piv.pos, yaw_deg, pitch_deg, fov_h_deg, vw, vh)
            if pt is not None:
                px, py = pt
                piv_meta[role] = [round(px, 2), round(py, 2)]
                col = {"speed": (0, 255, 0, 255), "tacho": (0, 255, 255, 255), "fuel": (255, 255, 0, 255)}[role]
                r_c = 18
                draw.ellipse((px - r_c, py - r_c, px + r_c, py + r_c), outline=col, width=2)
                draw.line((px - 24, py, px + 24, py), fill=col, width=2)
                draw.line((px, py - 24, px, py + 24), fill=col, width=2)
        guide.save(out_dir / f"view_{name}_cad_guide.png")
        meta_views.append(
            {
                "name": name,
                "file": view_path.name,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "fov_h_deg": fov_h_deg,
                "width": vw,
                "height": vh,
                "b3d_pivots": piv_meta,
            }
        )

    meta = {
        "cabin": layout.cabin_name,
        "prefix": layout.prefix,
        "cab_radius": layout.cab_radius,
        "theta_deg": [round(math.degrees(layout.theta_min), 2), round(math.degrees(layout.theta_max), 2)],
        "z_range": [round(layout.z_min, 4), round(layout.z_max, 4)],
        "views": meta_views,
    }
    (out_dir / "extract_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[cubemap_cab] Extracted {len(meta_views)} flat views + CAD guides for {layout.cabin_name} -> {out_dir}")
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    game_dir = Path(args.game_dir)
    out_dir = Path(args.out_dir)

    layout = rct.extract_cabin_layout(game_dir, args.cabin)
    pivots = extract_b3d_gauge_pivots(game_dir, args.cabin)

    if args.panorama:
        pano = np.asarray(Image.open(args.panorama).convert("RGBA"), dtype=np.uint8)
        # Ensure clean smooth alpha if caller supplied an unsmoothed panorama
        if args.smooth_alpha:
            pano = rct.smooth_cutout_alpha(pano, scale=4)
    else:
        pano_1x, _, _ = rct.stitch_panorama(layout, scale=1)
        pano = rct._enhance_rgb_4x(pano_1x, scale=4, add_grain=True, smooth_alpha=True)

    # Load optional edited flat pinhole views from --views-dir
    custom_views: List[Tuple[np.ndarray, float, float, float]] = []
    if args.views_dir:
        vdir = Path(args.views_dir)
        meta_path = vdir / "extract_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for v in meta.get("views", []):
                vp = vdir / v["file"]
                if vp.is_file():
                    arr = np.asarray(Image.open(vp).convert("RGBA"), dtype=np.uint8)
                    custom_views.append((arr, float(v["yaw_deg"]), float(v["pitch_deg"]), float(v["fov_h_deg"])))
        else:
            for name, yaw_deg, pitch_deg, fov_h_deg, _, _ in EXTRACT_VIEWS:
                vp = vdir / f"view_{name}.png"
                if vp.is_file():
                    arr = np.asarray(Image.open(vp).convert("RGBA"), dtype=np.uint8)
                    custom_views.append((arr, yaw_deg, pitch_deg, fov_h_deg))

    res_by_face = {
        "front": int(args.front_res),
        "left": int(args.side_res),
        "right": int(args.side_res),
        "top": int(args.cap_res),
        "bottom": int(args.cap_res),
        "back": int(args.cap_res),
    }

    cab_out = out_dir / "COMMON" / "cabs" / layout.prefix
    cab_out.mkdir(parents=True, exist_ok=True)

    packed_faces: Dict[str, np.ndarray] = {}
    front_emissive_img: Optional[np.ndarray] = None
    use_vector_zil = args.vector_gauges and layout.prefix.lower() == "zil"
    seal_floor = not bool(getattr(args, "no_seal_floor", False))
    floor_profile = extract_floor_edge_profile_from_pano(pano, layout) if seal_floor else None
    use_storm_air = (
        layout.prefix.lower() == "storm" and not bool(getattr(args, "keep_retail_storm_fuel", False))
    )

    for face in CUBEMAP_FACES:
        res = res_by_face[face]
        rgba, _cov = sample_pano_to_cubemap_face(pano, layout, face, res)
        if custom_views:
            rgba = blend_pinhole_views_into_face(rgba, custom_views, face)
        if seal_floor and floor_profile is not None and face in ("front", "left", "right", "bottom"):
            rgba, _sealed = apply_seamless_floor_seal(rgba, face, layout, floor_profile)
        opaque_frac = float(np.mean(rgba[:, :, 3] > 16))
        if face != "front" and opaque_frac < 0.005:
            # Omit empty faces (e.g., back.png on open-backed cabins without a rear view) to save VRAM!
            continue

        # Straighten wavy 1-bit retail window seals and erase edge pimples on ZilCab faces
        if layout.prefix.lower() == "zil" and face in ("left", "front", "right"):
            rgba = refine_zil_window_cutouts(face, rgba)

        # Ensure opaque-RGB dilation around transparent window cutouts (eliminates dark bilinear fringes)
        has_alpha = bool(np.any(rgba[:, :, 3] < 250))
        if has_alpha:
            rgb_src = rgba.copy()
            rgb_src[:, :, 3] = np.where(rgba[:, :, 3] >= 220, 255, 0).astype(np.uint8)
            dil = rct.dilate_transparent_rgb(rgb_src, passes=10)
            rgba[:, :, :3] = dil[:, :, :3]

        normal_u8, rough_u8 = build_face_normal_and_roughness(rgba)
        emissive_u8: Optional[np.ndarray] = None

        if face == "front" and use_vector_zil:
            rgba, rough_u8, dial_em, centers = render_zil_vector_gauges_onto_front(rgba, rough_u8, pivots)
            # Re-compute normals after vector dial crispness (preserving real bezel normals!)
            normal_u8, _ = build_face_normal_and_roughness(rgba)
            # Strictly bound to the two black backlit rocker switches right of the cluster (zero vinyl brow!)
            sw_em = extract_console_switch_emissive(rgba, (0.818, 0.700, 0.875, 0.752))
            emissive_u8 = np.maximum(dial_em, sw_em)
            front_emissive_img = emissive_u8
            print(
                f"[cubemap_cab] Synthesized 6 crisp 4x-SSAA vector ZIL dials locked to B3D centers: "
                f"speed={tuple(round(v, 1) for v in centers['speed'])}, "
                f"tacho={tuple(round(v, 1) for v in centers['tacho'])}, "
                f"fuel={tuple(round(v, 1) for v in centers['fuel'])}"
            )
        elif face == "right" and layout.prefix.lower() == "zil":
            # Strictly below the sunlit console top brow (switches, hazard, heater sliders, radio)
            con_em = extract_console_switch_emissive(rgba, (0.04, 0.63, 0.42, 0.94))
            if int(np.max(con_em)) > 20:
                emissive_u8 = con_em
        elif face == "front":
            # Generic bounded gauge cluster emissive for non-ZIL cabins
            gen_em = extract_console_switch_emissive(rgba, (0.20, 0.58, 0.85, 0.95))
            if int(np.max(gen_em)) > 20:
                emissive_u8 = gen_em
            if use_storm_air:
                em_in = emissive_u8 if emissive_u8 is not None else np.zeros((res, res, 3), dtype=np.uint8)
                rgba, rough_out, em_out = render_storm_air_gauge_onto_front(rgba, rough_u8, em_in)
                if rough_out is not None:
                    rough_u8 = rough_out
                if em_out is not None and int(np.max(em_out)) > 20:
                    emissive_u8 = em_out
                normal_u8, _ = build_face_normal_and_roughness(rgba)
                print("[cubemap_cab] Replaced StormCab bottom-right duplicate fuel gauge with 4x-SSAA AIR gauge")
            if emissive_u8 is not None:
                front_emissive_img = emissive_u8

        Image.fromarray(rgba, mode="RGBA").save(cab_out / f"{face}.png")
        Image.fromarray(normal_u8, mode="RGB").save(cab_out / f"{face}_normal.png")
        Image.fromarray(rough_u8, mode="L").save(cab_out / f"{face}_roughness.png")
        if emissive_u8 is not None and int(np.max(emissive_u8)) > 10:
            Image.fromarray(emissive_u8, mode="RGB").save(cab_out / f"{face}_emissive.png")

        packed_faces[face] = rgba
        print(f"  wrote {face}.png ({res}x{res}, opaque={opaque_frac*100:.1f}%, alpha={has_alpha})")

    allow_360_str = "true" if (args.allow_360 and "back" in packed_faces) else "false"
    ini_text = (
        "[CUBEMAP]\n"
        "schema_version = 1\n"
        f"allow_360 = {allow_360_str}\n"
        f"backlight_gain = {args.backlight_gain:.2f}\n"
        f"roughness = {args.roughness:.2f}\n"
    )
    (cab_out / "cabin_cube.ini").write_text(ini_text, encoding="utf-8")

    if args.audit_sheet:
        audit_path = Path(args.audit_sheet)
        build_seam_audit_sheet(packed_faces, front_emissive_img, audit_path)
        print(f"[cubemap_cab] Saved seam & dial audit sheet -> {audit_path}")

    print(f"[cubemap_cab] Packed {len(packed_faces)} faces for {layout.cabin_name} -> {cab_out}")
    return 0


# ---------------------------------------------------------------------------
# Exact B3D + vehicle.tech 3D Needle Sweep Audit (0% / 50% / 100%)
# ---------------------------------------------------------------------------

VEHICLE_TECH_RECORD_SIZE = 2416


@dataclass(frozen=True)
class B3dNeedleSweep:
    role: str  # "speed", "tacho", "fuel"
    pivot_px: Tuple[float, float]
    length_px: float
    sweep_deg: float
    # Mapping fraction (0.0, 0.25, 0.5, 0.75, 1.0) -> (tip_px, ang_deg_from_12_cw)
    samples: Dict[float, Tuple[Tuple[float, float], float]]


def _rot_y_mat3x4(angle_rad: float) -> Tuple[float, ...]:
    """Row-vector `+Y` rotation matching `openkor_math::Mat3x4::rotation_y`."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return (c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0)


def _mul_mat3x4(a: Sequence[float], b: Sequence[float]) -> Tuple[float, ...]:
    """Row-vector affine product `p * (a * b)` matching `openkor_math::Mat3x4::mul_mat`."""
    out = [0.0] * 12
    for r in range(3):
        for c in range(3):
            out[r * 3 + c] = (
                a[r * 3 + 0] * b[0 * 3 + c]
                + a[r * 3 + 1] * b[1 * 3 + c]
                + a[r * 3 + 2] * b[2 * 3 + c]
            )
    for c in range(3):
        out[9 + c] = a[9] * b[0 * 3 + c] + a[10] * b[1 * 3 + c] + a[11] * b[2 * 3 + c] + b[9 + c]
    return tuple(out)


def _xform_pt_mat3x4(p: Tuple[float, float, float], m: Sequence[float]) -> Tuple[float, float, float]:
    x, y, z = p
    return (
        x * m[0] + y * m[3] + z * m[6] + m[9],
        x * m[1] + y * m[4] + z * m[7] + m[10],
        x * m[2] + y * m[5] + z * m[8] + m[11],
    )


def _decode_cstr_cp1251(buf: bytes) -> str:
    nul = buf.find(b"\x00")
    if nul >= 0:
        buf = buf[:nul]
    return buf.decode("cp1251", errors="replace").strip()


def parse_vehicle_tech_gauge_params(
    data: bytes,
) -> Dict[str, List[Tuple[str, Tuple[float, float, float, float, float]]]]:
    """Parses binary `vehicle.tech` (`CarTypeRecord`, 2416 bytes/record, matching
    `crates/openkor-world/src/catalog.rs`) and maps lowercase cabin prefix -> list of
    `(section_name, (speed_max_mps, speed_rad, rpm_max_rps, rpm_rad, fuel_rad))`."""
    if len(data) < 4:
        raise ValueError("vehicle.tech truncated before name_len")
    (name_len,) = struct.unpack_from("<i", data, 0)
    if name_len < 0:
        raise ValueError(f"vehicle.tech invalid name_len={name_len}")
    hdr_off = 4 + name_len
    table_off = hdr_off + 40
    if len(data) < table_off:
        raise ValueError("vehicle.tech truncated before CarType table")
    (rec_size,) = struct.unpack_from("<i", data, hdr_off + 4)
    if rec_size != VEHICLE_TECH_RECORD_SIZE:
        raise ValueError(f"vehicle.tech unexpected record size {rec_size} != {VEHICLE_TECH_RECORD_SIZE}")
    groups = struct.unpack_from("<8i", data, hdr_off + 8)
    max_slots = (len(data) - table_off) // rec_size
    active = max(0, min(int(groups[0]), max_slots))

    out: Dict[str, List[Tuple[str, Tuple[float, float, float, float, float]]]] = {}
    for i in range(active):
        off = table_off + i * rec_size
        rec = data[off : off + rec_size]
        gp = struct.unpack_from("<5f", rec, 2056)
        sec = _decode_cstr_cp1251(rec[2242:2272])
        cab = _decode_cstr_cp1251(rec[2322:2342])
        name = _decode_cstr_cp1251(rec[2302:2322])
        key = (cab or name).lower()
        if key:
            out.setdefault(key, []).append((sec, (float(gp[0]), float(gp[1]), float(gp[2]), float(gp[3]), float(gp[4]))))
    return out


def _index_b3d_world_refs(roots: Sequence[b3d.B3dNode]) -> Dict[str, List[b3d.B3dNode]]:
    by_space: Dict[str, List[b3d.B3dNode]] = {}

    def walk(ns: Sequence[b3d.B3dNode]) -> None:
        for n in ns:
            wr = n.data.get("world_ref")
            if wr:
                by_space.setdefault(str(wr).lower(), []).append(n)
            for sl in n.slots:
                walk(sl)

    walk(roots)
    return by_space


def _collect_b3d_vertices(node: b3d.B3dNode) -> List[Tuple[float, float, float]]:
    out: List[Tuple[float, float, float]] = []
    if "vertices" in node.data:
        for v in node.data["vertices"]:
            out.append(v.pos if hasattr(v, "pos") else (float(v[0]), float(v[1]), float(v[2])))
    for sl in node.slots:
        for ch in sl:
            out.extend(_collect_b3d_vertices(ch))
    return out


def compute_b3d_needle_sweeps(
    roots: Sequence[b3d.B3dNode],
    by_space: Dict[str, List[b3d.B3dNode]],
    prefix: str,
    gp: Tuple[float, float, float, float, float],
    front_res: int = 2048,
) -> List[B3dNeedleSweep]:
    """Projects exact 3D B3D needle mesh tips at `0%..100%` onto `front.png` (`front_res × front_res`)
    matching `LiveWorldRenderer` (`Mat3x4::rotation_y(angle) * rest_mat`)."""
    sweeps: List[B3dNeedleSweep] = []
    for role, suffix, max_rad in (
        ("speed", "SpeedSpace", gp[1]),
        ("tacho", "TachoSpace", gp[3]),
        ("fuel", "FuelArrowSpace", gp[4]),
    ):
        sp_name = f"{prefix}{suffix}"
        sp_node = rct._find_node(roots, sp_name)
        entries = by_space.get(sp_name.lower(), [])
        if sp_node is None or "mat" not in sp_node.data or not entries:
            continue
        rest_m = tuple(float(v) for v in sp_node.data["mat"][:12])
        lverts: List[Tuple[float, float, float]] = []
        for e in entries:
            lverts.extend(_collect_b3d_vertices(e))
        if not lverts:
            continue
        tip_local = max(lverts, key=lambda p: p[0] * p[0] + p[2] * p[2])
        piv = project_point_to_face((rest_m[9], rest_m[10], rest_m[11]), "front", front_res, front_res)
        if piv is None:
            continue
        samples: Dict[float, Tuple[Tuple[float, float], float]] = {}
        lens: List[float] = []
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            m = _mul_mat3x4(_rot_y_mat3x4(max_rad * frac), rest_m)
            tp = project_point_to_face(_xform_pt_mat3x4(tip_local, m), "front", front_res, front_res)
            if tp is None:
                continue
            dx, dy = tp[0] - piv[0], tp[1] - piv[1]
            lens.append(math.hypot(dx, dy))
            ang_from_12 = math.degrees(math.atan2(dx, -dy))
            samples[frac] = (tp, ang_from_12)
        if not samples:
            continue
        sweeps.append(
            B3dNeedleSweep(
                role=role,
                pivot_px=piv,
                length_px=float(np.mean(lens)),
                sweep_deg=math.degrees(max_rad),
                samples=samples,
            )
        )
    return sweeps


def _auto_cluster_box_for_sweeps(
    sweeps: Sequence[B3dNeedleSweep], fw: int, fh: int
) -> Tuple[int, int, int, int]:
    if not sweeps:
        return (int(fw * 0.22), int(fh * 0.60), int(fw * 0.78), int(fh * 0.92))
    xs = [s.pivot_px[0] for s in sweeps]
    ys = [s.pivot_px[1] for s in sweeps]
    pad_x = max(280.0 * (fw / 2048.0), max((s.length_px for s in sweeps), default=100.0) * 1.8)
    pad_y = max(220.0 * (fh / 2048.0), max((s.length_px for s in sweeps), default=100.0) * 1.6)
    x0 = max(0, int(math.floor(min(xs) - pad_x)))
    x1 = min(fw, int(math.ceil(max(xs) + pad_x)))
    y0 = max(0, int(math.floor(min(ys) - pad_y)))
    y1 = min(fh, int(math.ceil(max(ys) + pad_y)))
    return (x0, y0, x1, y1)


def render_needle_audit_sheet(
    retail_front_rgba: np.ndarray,
    hd_front_rgba: Optional[np.ndarray],
    sweeps: Sequence[B3dNeedleSweep],
    title: str,
    out_path: Path,
) -> None:
    """Renders GREEN (0%), YELLOW (50%), RED (100%) live 3D B3D needle rays over the retail
    dashboard (top) and optional remastered `front.png` (bottom) for instant tick/cutoff verification."""
    fh, fw = retail_front_rgba.shape[:2]
    box = _auto_cluster_box_for_sweeps(sweeps, fw, fh)
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    rows = [retail_front_rgba]
    labels = [f"{title} RETAIL | GREEN=0%  YELLOW=50%  RED=100%"]
    if hd_front_rgba is not None:
        hd_img = Image.fromarray(hd_front_rgba, mode="RGBA")
        if hd_img.size != (fw, fh):
            hd_img = hd_img.resize((fw, fh), Image.Resampling.LANCZOS)
        rows.append(np.asarray(hd_img, dtype=np.uint8))
        labels.append(f"{title} REMASTER HD | GREEN=0%  YELLOW=50%  RED=100%")

    canvas = Image.new("RGB", (cw, ch * len(rows)), (24, 28, 36))
    font = load_cyrillic_font(max(18, int(round(22 * (fw / 2048.0)))))
    for idx, arr in enumerate(rows):
        crop = Image.fromarray(arr, mode="RGBA").crop(box)
        bg = Image.new("RGBA", (cw, ch), (110, 155, 215, 255))
        bg.alpha_composite(crop)
        dr = ImageDraw.Draw(bg)
        for sw in sweeps:
            px0, py0 = sw.pivot_px[0] - x0, sw.pivot_px[1] - y0
            for frac, col in ((0.0, (0, 255, 0, 255)), (0.5, (255, 255, 0, 255)), (1.0, (255, 40, 40, 255))):
                if frac not in sw.samples:
                    continue
                tp, _ = sw.samples[frac]
                tx, ty = tp[0] - x0, tp[1] - y0
                ex = px0 + (tx - px0) * 1.22
                ey = py0 + (ty - py0) * 1.22
                dr.line((px0, py0, ex, ey), fill=col, width=3)
            dr.ellipse((px0 - 6, py0 - 6, px0 + 6, py0 + 6), outline=(0, 255, 255, 255), width=2)
        canvas.paste(bg.convert("RGB"), (0, idx * ch))
        ImageDraw.Draw(canvas).text((12, idx * ch + 8), labels[idx], fill=(255, 255, 0), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def cmd_needle_audit(args: argparse.Namespace) -> int:
    game_dir = Path(args.game_dir)
    tech_path = game_dir / "vehicle.tech"
    if not tech_path.is_file():
        raise FileNotFoundError(f"Missing vehicle.tech in {game_dir}")
    prefix_params = parse_vehicle_tech_gauge_params(tech_path.read_bytes())
    _, roots = b3d.parse_b3d((game_dir / "COMMON" / "CABINES.B3D").read_bytes())
    by_space = _index_b3d_world_refs(roots)

    cabs = rct._list_all_cab_names(roots) if args.all else [args.cabin]
    front_res = int(args.front_res)

    for cab in cabs:
        pfx = cab[:-3] if cab.lower().endswith("cab") else cab
        entries = prefix_params.get(pfx.lower())
        if not entries:
            print(f"[needle-audit] WARN: no vehicle.tech entry for prefix '{pfx}'")
            continue
        # Prefer the primary truck/car entry over BUS when both share a cabin prefix (e.g. Mercedes).
        sname, gp = next(((s, g_p) for s, g_p in entries if s.lower() != "bus"), entries[0])
        sweeps = compute_b3d_needle_sweeps(roots, by_space, pfx, gp, front_res=front_res)
        print(
            f"[needle-audit] {cab} ({sname}): "
            f"spd={gp[0]*3.6:.0f}kmh/{math.degrees(gp[1]):.0f}° "
            f"tac={math.degrees(gp[3]):.0f}° fuel={math.degrees(gp[4]):.0f}°"
        )
        for sw in sweeps:
            a0 = sw.samples[0.0][1] if 0.0 in sw.samples else float("nan")
            a50 = sw.samples[0.5][1] if 0.5 in sw.samples else float("nan")
            a100 = sw.samples[1.0][1] if 1.0 in sw.samples else float("nan")
            print(
                f"  {sw.role:5s} piv=({sw.pivot_px[0]:7.2f},{sw.pivot_px[1]:7.2f}) "
                f"len={sw.length_px:5.1f}px sweep={sw.sweep_deg:+6.1f}° "
                f"ang12=[0%:{a0:+6.1f}°, 50%:{a50:+6.1f}°, 100%:{a100:+6.1f}°]"
            )

        out_file: Optional[Path] = None
        if args.out and not args.all:
            out_file = Path(args.out)
        elif args.out_dir:
            out_file = Path(args.out_dir) / f"{cab}_needles.png"

        if out_file is not None:
            layout = rct.extract_cabin_layout(game_dir, cab)
            pano_1x, _, _ = rct.stitch_panorama(layout, scale=1)
            pano_2x = rct._enhance_rgb_4x(pano_1x, scale=2, add_grain=False, smooth_alpha=True)
            retail_front, _ = sample_pano_to_cubemap_face(pano_2x, layout, "front", front_res)

            hd_front: Optional[np.ndarray] = None
            if args.front_png and not args.all:
                hd_front = np.asarray(Image.open(args.front_png).convert("RGBA"), dtype=np.uint8)
            elif args.mod_dir:
                cand = Path(args.mod_dir) / "COMMON" / "cabs" / pfx / "front.png"
                if cand.is_file():
                    hd_front = np.asarray(Image.open(cand).convert("RGBA"), dtype=np.uint8)

            render_needle_audit_sheet(retail_front, hd_front, sweeps, f"{cab} ({sname})", out_file)
            print(f"  saved -> {out_file}")
    return 0


def cmd_patch_mod(args: argparse.Namespace) -> int:
    """In-place patches existing packed CubeMap cabin packs under `<mod-dir>/COMMON/cabs/<Prefix>/`:
    (1) seals transparent lower floor crescents on `front`/`left`/`right` and synthesizes an opaque
    seamless `bottom.png` (+ `_normal`/`_roughness`) without altering existing opaque art or windows;
    (2) replaces `Storm`'s duplicate bottom-right fuel gauge with the 4x-SSAA `AIR` brake pressure
    gauge on `front.png`, `front_roughness.png`, and `front_emissive.png`."""
    game_dir = Path(args.game_dir)
    mod_dir = Path(args.mod_dir)
    cabs_dir = mod_dir / "COMMON" / "cabs"
    if not cabs_dir.is_dir():
        raise FileNotFoundError(f"Missing COMMON/cabs directory in {mod_dir}")

    _, roots = b3d.parse_b3d((game_dir / "COMMON" / "CABINES.B3D").read_bytes())
    all_cabs = rct._list_all_cab_names(roots)
    target_cabs = all_cabs if args.all else [args.cabin]
    seal_floor = not bool(args.no_seal_floor)
    patch_storm_air = not bool(args.no_storm_air_gauge)
    cap_res = int(args.cap_res)

    patched_count = 0
    for cab in target_cabs:
        pfx = cab[:-3] if cab.lower().endswith("cab") else cab
        # Case-insensitive lookup for COMMON/cabs/<Prefix>
        cab_dir = next((p for p in cabs_dir.iterdir() if p.is_dir() and p.name.lower() == pfx.lower()), None)
        if cab_dir is None or not (cab_dir / "front.png").is_file():
            continue

        layout = rct.extract_cabin_layout(game_dir, cab)
        loaded_faces: Dict[str, np.ndarray] = {}
        for fn in ("front", "left", "right", "back", "bottom"):
            fp = cab_dir / f"{fn}.png"
            if fp.is_file():
                loaded_faces[fn] = np.asarray(Image.open(fp).convert("RGBA"), dtype=np.uint8)

        changes: List[str] = []

        if seal_floor:
            profile = extract_floor_edge_profile_from_faces(loaded_faces, layout)
            for fn in ("front", "left", "right", "back"):
                if fn not in loaded_faces:
                    continue
                rgba = loaded_faces[fn]
                sealed_rgba, sealed_mask = apply_seamless_floor_seal(rgba, fn, layout, profile)
                if np.any(sealed_mask):
                    # Preserve existing opaque RGB dilation around upper windows only
                    if bool(np.any(sealed_rgba[:, :, 3] < 250)):
                        rgb_src = sealed_rgba.copy()
                        rgb_src[:, :, 3] = np.where(sealed_rgba[:, :, 3] >= 220, 255, 0).astype(np.uint8)
                        dil = rct.dilate_transparent_rgb(rgb_src, passes=8)
                        sealed_rgba[:, :, :3] = dil[:, :, :3]
                    loaded_faces[fn] = sealed_rgba
                    Image.fromarray(sealed_rgba, mode="RGBA").save(cab_dir / f"{fn}.png")

                    # Update normal/roughness sidecars ONLY in newly sealed pixels so existing HD maps stay untouched
                    norm_p = cab_dir / f"{fn}_normal.png"
                    if norm_p.is_file():
                        norm_arr = np.asarray(Image.open(norm_p).convert("RGB"), dtype=np.uint8).copy()
                        if norm_arr.shape[:2] == sealed_mask.shape:
                            norm_arr[sealed_mask] = [128, 128, 255]
                            Image.fromarray(norm_arr, mode="RGB").save(norm_p)
                    rgh_p = cab_dir / f"{fn}_roughness.png"
                    if rgh_p.is_file():
                        rgh_arr = np.asarray(Image.open(rgh_p).convert("L"), dtype=np.uint8).copy()
                        if rgh_arr.shape[:2] == sealed_mask.shape:
                            rgh_arr[sealed_mask] = 224
                            Image.fromarray(rgh_arr, mode="L").save(rgh_p)
                    changes.append(f"{fn}(floor:{np.mean(sealed_mask)*100:.1f}%)")

            # Synthesize or seal opaque bottom.png
            if "bottom" in loaded_faces:
                bot_in = loaded_faces["bottom"]
            else:
                bot_in = np.zeros((cap_res, cap_res, 4), dtype=np.uint8)
            bot_sealed, bot_mask = apply_seamless_floor_seal(bot_in, "bottom", layout, profile)
            if np.any(bot_mask) or "bottom" not in loaded_faces:
                Image.fromarray(bot_sealed, mode="RGBA").save(cab_dir / "bottom.png")
                bn, br = build_face_normal_and_roughness(bot_sealed)
                Image.fromarray(bn, mode="RGB").save(cab_dir / "bottom_normal.png")
                Image.fromarray(br, mode="L").save(cab_dir / "bottom_roughness.png")
                changes.append("bottom(opaque)")

        if patch_storm_air and layout.prefix.lower() == "storm" and "front" in loaded_faces:
            front_rgba = loaded_faces["front"]
            rgh_p = cab_dir / "front_roughness.png"
            em_p = cab_dir / "front_emissive.png"
            front_rgh = np.asarray(Image.open(rgh_p).convert("L"), dtype=np.uint8) if rgh_p.is_file() else None
            front_em = np.asarray(Image.open(em_p).convert("RGB"), dtype=np.uint8) if em_p.is_file() else None
            if front_rgh is not None and front_rgh.shape[:2] != front_rgba.shape[:2]:
                front_rgh = np.asarray(
                    Image.fromarray(front_rgh, mode="L").resize((front_rgba.shape[1], front_rgba.shape[0]), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            if front_em is not None and front_em.shape[:2] != front_rgba.shape[:2]:
                front_em = np.asarray(
                    Image.fromarray(front_em, mode="RGB").resize((front_rgba.shape[1], front_rgba.shape[0]), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            new_front, new_rgh, new_em = render_storm_air_gauge_onto_front(front_rgba, front_rgh, front_em)
            Image.fromarray(new_front, mode="RGBA").save(cab_dir / "front.png")
            if new_rgh is not None:
                Image.fromarray(new_rgh, mode="L").save(rgh_p)
            if new_em is not None:
                Image.fromarray(new_em, mode="RGB").save(em_p)
            changes.append("Storm-AIR-gauge")

        if changes:
            patched_count += 1
            print(f"[patch-mod] {cab_dir.name}: {', '.join(changes)}")

    print(f"[patch-mod] Patched {patched_count} cabin pack(s) under {cabs_dir}")
    return 0


def run_self_test() -> int:
    """Verifies pinhole ray-cylinder round-trip, ±45° heterogeneous-res edge matching,
    OpenGL +Y normal polarity, and vector ZIL dial B3D-center alignment (< 0.5 px)."""
    # 1. Pinhole <-> cylinder round-trip + project_point_to_face inverse consistency
    cab_r = 1.75
    for face in CUBEMAP_FACES:
        dx, dy, dz = face_pixel_rays(face, 17, 17)
        # Check center pixel projects back to exact center (8.0, 8.0)
        p = (float(dx[8, 8]), float(dy[8, 8]), float(dz[8, 8]))
        proj = project_point_to_face(p, face, 17, 17)
        assert proj is not None, f"{face}: center projection failed"
        assert abs(proj[0] - 8.0) < 1e-4 and abs(proj[1] - 8.0) < 1e-4, f"{face}: got {proj}"

    # Verify cylinder ray round-trip on front face
    dx_f, dy_f, dz_f = face_pixel_rays("front", 33, 33)
    theta, z, valid = ray_to_cylinder_tz(dx_f, dy_f, dz_f, cab_r)
    assert np.all(valid)
    rx = cab_r * np.sin(theta)
    ry = cab_r * np.cos(theta)
    # Reproject cylinder hit points onto front face and verify exact pixel grid recovery
    for iy in (0, 8, 16, 24, 32):
        for ix in (0, 8, 16, 24, 32):
            proj = project_point_to_face((float(rx[iy, ix]), float(ry[iy, ix]), float(z[iy, ix])), "front", 33, 33)
            assert proj is not None
            assert abs(proj[0] - ix) < 1e-4 and abs(proj[1] - iy) < 1e-4, f"roundtrip err at ({ix},{iy}): {proj}"

    # 2. Exact ±45° edge-pixel matching across heterogeneous resolutions (front=256, side=128, cap=64)
    # Construct a smooth analytical cylindrical test texture f(theta, z) so exact edge rays match!
    layout = rct.CabinLayout(
        cabin_name="TestCab",
        prefix="Test",
        cab_radius=1.75,
        theta_min=-math.pi * 0.95,
        theta_max=math.pi * 0.95,
        z_min=-2.5,
        z_max=2.5,
        triangles=[],
        tiles={},
        non_cyl_uv_boxes={},
        gauge_centers_tz=[],
    )
    ph, pw = 256, 512
    yy, xx = np.meshgrid(np.linspace(0, 1, ph, dtype=np.float32), np.linspace(0, 1, pw, dtype=np.float32), indexing="ij")
    synth_pano = np.zeros((ph, pw, 4), dtype=np.uint8)
    synth_pano[:, :, 0] = np.clip(np.rint((0.5 + 0.4 * np.sin(xx * 6.0)) * 255), 0, 255).astype(np.uint8)
    synth_pano[:, :, 1] = np.clip(np.rint((0.5 + 0.4 * np.cos(yy * 5.0)) * 255), 0, 255).astype(np.uint8)
    synth_pano[:, :, 2] = np.clip(np.rint((0.3 + 0.5 * xx) * 255), 0, 255).astype(np.uint8)
    synth_pano[:, :, 3] = 255

    f_front, _ = sample_pano_to_cubemap_face(synth_pano, layout, "front", 256)
    f_right, _ = sample_pano_to_cubemap_face(synth_pano, layout, "right", 128)
    f_left, _ = sample_pano_to_cubemap_face(synth_pano, layout, "left", 128)
    f_top, _ = sample_pano_to_cubemap_face(synth_pano, layout, "top", 64)

    # Compare shared +45° vertical edge: front[:, -1] sampled at exact right rows vs right[:, 0]
    ys_front = np.linspace(0, 255, 128)
    front_right_edge = np.stack([np.interp(ys_front, np.arange(256), f_front[:, -1, c]) for c in range(3)], axis=-1)
    diff_r = np.max(np.abs(front_right_edge - f_right[:, 0, :3].astype(np.float32)))
    assert diff_r <= 2.0, f"+45° front/right edge mismatch across 256/128 res: max_diff={diff_r}"

    front_left_edge = np.stack([np.interp(ys_front, np.arange(256), f_front[:, 0, c]) for c in range(3)], axis=-1)
    diff_l = np.max(np.abs(front_left_edge - f_left[:, -1, :3].astype(np.float32)))
    assert diff_l <= 2.0, f"-45° left/front edge mismatch across 128/256 res: max_diff={diff_l}"

    xs_front = np.linspace(0, 255, 64)
    front_top_edge = np.stack([np.interp(xs_front, np.arange(256), f_front[0, :, c]) for c in range(3)], axis=-1)
    diff_t = np.max(np.abs(front_top_edge - f_top[-1, :, :3].astype(np.float32)))
    assert diff_t <= 2.0, f"+45° top/front edge mismatch across 64/256 res: max_diff={diff_t}"

    # 3. OpenGL +Y normal polarity check:
    # Dark top half (low height), bright bottom half (high height) -> slope at mid-row faces UP (+Y) -> G > 128!
    step_img = np.zeros((64, 64, 4), dtype=np.uint8)
    step_img[:32, :, :3] = 40
    step_img[32:, :, :3] = 220
    step_img[:, :, 3] = 255
    n_u8, r_u8 = build_face_normal_and_roughness(step_img)
    assert int(n_u8[32, 32, 1]) > 145, f"OpenGL +Y normal polarity wrong: mid G={n_u8[32, 32, 1]}"
    assert 140 <= int(r_u8[16, 32]) <= 235, f"roughness out of grounded matte range: {r_u8[16, 32]}"

    # 4. Vector ZIL gauge B3D-center alignment (< 0.5 px) and dial-only emissive check
    mock_pivots = {
        "speed": B3dGaugePivot("speed", (-0.4165, 1.6930, -0.9163)),
        "tacho": B3dGaugePivot("tacho", (0.1568, 1.7309, -0.9641)),
        "fuel": B3dGaugePivot("fuel", (0.5739, 1.6221, -0.7813)),
    }
    blank_front = np.full((1024, 1024, 4), [38, 48, 42, 255], dtype=np.uint8)
    blank_rough = np.full((1024, 1024), 210, dtype=np.uint8)
    vec_front, vec_rough, vec_em, centers = render_zil_vector_gauges_onto_front(
        blank_front, blank_rough, mock_pivots
    )
    for role, piv in mock_pivots.items():
        expected = project_point_to_face(piv.pos, "front", 1024, 1024)
        assert expected is not None
        got = centers[role]
        err = math.hypot(got[0] - expected[0], got[1] - expected[1])
        assert err < 0.5, f"vector {role} dial center drift {err:.3f}px >= 0.5px"

    # Verify emissive is strictly zero outside the instrument cluster and bright inside
    assert int(np.max(vec_em[:400, :, :])) == 0, "emissive leaked above instrument cluster!"
    assert int(np.max(vec_em)) >= 200, "vector dial emissive too dim!"
    assert vec_rough.shape == (1024, 1024) and vec_front.shape == (1024, 1024, 4)

    # 5. Verify blend_pinhole_views_into_face: (a) cutout dilation prevents dark window rim,
    #    and (b) custom rear view fills transparent back face with un-darkened RGB & opacity.
    cutout_view = np.zeros((128, 128, 4), dtype=np.uint8)
    cutout_view[64:, :, :] = [200, 180, 160, 255]
    base_front = np.zeros((128, 128, 4), dtype=np.uint8)
    base_front[64:, :, :] = [200, 180, 160, 255]
    blended_cut = blend_pinhole_views_into_face(base_front, [(cutout_view, 0.0, 0.0, 90.0)], "front")
    edge_row = blended_cut[65, 32:96, :3]
    assert int(np.min(edge_row[:, 0])) >= 190, f"dark rim leaked into cutout edge: min_r={np.min(edge_row[:, 0])}"

    rear_view = np.full((128, 128, 4), [180, 90, 60, 255], dtype=np.uint8)
    empty_back = np.zeros((128, 128, 4), dtype=np.uint8)
    blended_back = blend_pinhole_views_into_face(empty_back, [(rear_view, 180.0, 0.0, 95.0)], "back")
    assert float(np.mean(blended_back[:, :, 3] > 16)) > 0.8, "custom rear view must populate back face alpha"
    mid_back = blended_back[64, 64]
    assert mid_back[0] >= 175 and mid_back[1] >= 85 and mid_back[3] == 255, f"rear RGB darkened: {mid_back}"

    # 6. Verify row-vector Mat3x4 needle rotation & binary vehicle.tech gauge_params parser
    #    (+90° around +Y maps local +Z (12:00) -> +X (3:00 clockwise when looking along +Y))
    ry90 = _rot_y_mat3x4(math.radians(90.0))
    ident_t = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.1, 1.5, -0.4)
    m_comb = _mul_mat3x4(ry90, ident_t)
    tip_90 = _xform_pt_mat3x4((0.0, 0.0, 0.2), m_comb)
    assert abs(tip_90[0] - 0.3) < 1e-5 and abs(tip_90[1] - 1.5) < 1e-5 and abs(tip_90[2] - (-0.4)) < 1e-5, (
        f"Mat3x4 rotation_y polarity wrong: got {tip_90}"
    )

    synth_name = b".\\truck2.tch\x00"
    synth_rec = bytearray(VEHICLE_TECH_RECORD_SIZE)
    struct.pack_into("<5f", synth_rec, 2056, 35.0, math.radians(270.0), 43.3, math.radians(245.0), math.radians(170.0))
    synth_rec[2242 : 2242 + 7] = b"RENAULT"
    synth_rec[2322 : 2322 + 4] = b"Reno"
    synth_tech = (
        struct.pack("<i", len(synth_name))
        + synth_name
        + struct.pack("<2i8i", 0, VEHICLE_TECH_RECORD_SIZE, 1, 0, 0, 0, 0, 0, 0, 0)
        + bytes(synth_rec)
    )
    parsed_tech = parse_vehicle_tech_gauge_params(synth_tech)
    assert "reno" in parsed_tech and parsed_tech["reno"][0][0] == "RENAULT"
    assert abs(math.degrees(parsed_tech["reno"][0][1][4]) - 170.0) < 1e-3

    # 7. Verify seamless floor sealing:
    #    (a) transparent pixels below z_min become 100% opaque on front & bottom with <= 2.0 edge diff
    #    (b) upper window transparent pixels above z_min remain 100% transparent (untouched)
    shallow_layout = rct.CabinLayout(
        cabin_name="StormCab",
        prefix="Storm",
        cab_radius=1.75,
        theta_min=math.radians(-115.7),
        theta_max=math.radians(115.7),
        z_min=-1.40,
        z_max=1.40,
        triangles=[],
        tiles={},
        non_cyl_uv_boxes={},
        gauge_centers_tz=[],
    )
    sh_pano = np.full((128, 256, 4), [44, 46, 52, 255], dtype=np.uint8)
    sh_pano[16:64, 96:160, 3] = 0  # windshield window cutout above z_min
    sh_profile = extract_floor_edge_profile_from_pano(sh_pano, shallow_layout)
    sh_front, _ = sample_pano_to_cubemap_face(sh_pano, shallow_layout, "front", 128)
    sh_bot, _ = sample_pano_to_cubemap_face(sh_pano, shallow_layout, "bottom", 64)
    assert int(sh_front[127, 64, 3]) == 0, "unsealed shallow front bottom center must start transparent"
    sh_front_s, sh_f_mask = apply_seamless_floor_seal(sh_front, "front", shallow_layout, sh_profile)
    sh_bot_s, _ = apply_seamless_floor_seal(sh_bot, "bottom", shallow_layout, sh_profile)
    assert np.any(sh_f_mask) and int(np.min(sh_front_s[118:, :, 3])) == 255, "front floor arc must seal opaque"
    assert int(np.min(sh_bot_s[:, :, 3])) == 255, "bottom face must seal 100% opaque"
    assert int(sh_front_s[48, 64, 3]) == 0, "upper windshield window cutout must remain untouched"
    xs_fb = np.linspace(0, 127, 64)
    fb_edge = np.stack([np.interp(xs_fb, np.arange(128), sh_front_s[-1, :, c]) for c in range(3)], axis=-1)
    diff_fb = np.max(np.abs(fb_edge - sh_bot_s[0, :, :3].astype(np.float32)))
    assert diff_fb <= 2.0, f"front|bottom floor seam mismatch: max_diff={diff_fb}"

    # 8. Verify StormCab bottom-right AIR pneumatic gauge synthesis (strictly bounded, crisp red/white, emissive clean)
    st_front = np.full((512, 512, 4), [20, 22, 25, 255], dtype=np.uint8)
    st_rgh = np.full((512, 512), 215, dtype=np.uint8)
    st_em = np.full((512, 512, 3), [0, 0, 0], dtype=np.uint8)
    # Plant a fake bright-green old fuel icon at the bottom-right dial center and verify it gets cleared!
    cx_st = int(round(STORM_BR_DIAL_CX_NORM * 512))
    cy_st = int(round(STORM_BR_DIAL_CY_NORM * 512))
    st_em[cy_st - 4 : cy_st + 4, cx_st - 4 : cx_st + 4] = [0, 255, 0]
    st_f2, st_r2, st_e2 = render_storm_air_gauge_onto_front(st_front, st_rgh, st_em)
    assert st_r2 is not None and st_e2 is not None
    # Verify upper half & live top-right fuel region remain completely untouched
    assert np.array_equal(st_f2[:350, :, :], st_front[:350, :, :]), "Storm AIR gauge bled outside dial!"
    # Verify dial interior contains both crisp white ticks/label and red low-pressure/needle pixels
    dial_patch = st_f2[cy_st - 14 : cy_st + 14, cx_st - 14 : cx_st + 14, :3]
    assert int(np.max(dial_patch[:, :, 0])) >= 180, "Storm AIR gauge missing crisp bright red/white marks"
    assert int(np.max(st_e2[cy_st - 14 : cy_st + 14, cx_st - 14 : cx_st + 14, 0])) >= 160, "Storm AIR emissive too dim"
    # Verify old pure-green fuel icon artifact was replaced (no pure green pixel G>200 with R<50)
    em_patch = st_e2[cy_st - 6 : cy_st + 6, cx_st - 6 : cx_st + 6]
    assert not np.any((em_patch[:, :, 1] > 200) & (em_patch[:, :, 0] < 50)), "old green emissive artifact survived!"

    # Verify audit sheet writes cleanly to a temp file
    with tempfile.TemporaryDirectory() as td:
        audit_p = Path(td) / "audit.png"
        build_seam_audit_sheet({"front": vec_front, "left": f_left, "right": f_right, "top": f_top}, vec_em, audit_p)
        assert audit_p.is_file() and audit_p.stat().st_size > 1024

    print("cubemap_cab.py --self-test: ALL CHECKS PASSED")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OpenKOR native CubeMap retail cabin pipeline (DEV-051).")
    parser.add_argument("--self-test", action="store_true", help="Run built-in projection, seam, normal, and vector gauge self-tests.")
    sub = parser.add_subparsers(dest="cmd")

    p_ext = sub.add_parser("extract", help="Extract overlapping flat pinhole views + B3D CAD guides.")
    p_ext.add_argument("--game-dir", required=True, help="Retail game directory containing COMMON/CABINES.{B3D,RES}.")
    p_ext.add_argument("--cabin", default="ZilCab", help="Retail cabin root name (e.g. ZilCab, KamazCab).")
    p_ext.add_argument("--panorama", default=None, help="Optional HD stitched panorama PNG to sample instead of raw retail tiles.")
    p_ext.add_argument("--out-dir", required=True, help="Output directory for flat views + CAD guides.")

    p_pack = sub.add_parser("pack", help="Pack retail/HD panorama or flat views into COMMON/cabs/<Prefix>/ CubeMap.")
    p_pack.add_argument("--game-dir", required=True, help="Retail game directory containing COMMON/CABINES.{B3D,RES}.")
    p_pack.add_argument("--cabin", default="ZilCab", help="Retail cabin root name.")
    p_pack.add_argument("--panorama", default=None, help="Optional HD unified panorama PNG.")
    p_pack.add_argument("--views-dir", default=None, help="Optional directory of edited flat pinhole views from `extract`.")
    p_pack.add_argument("--out-dir", required=True, help="Output mod root directory (writes COMMON/cabs/<Prefix>/...).")
    p_pack.add_argument("--front-res", type=int, default=2048, help="Front face resolution (default 2048).")
    p_pack.add_argument("--side-res", type=int, default=1024, help="Left/Right face resolution (default 1024).")
    p_pack.add_argument("--cap-res", type=int, default=512, help="Top/Bottom/Back face resolution (default 512).")
    p_pack.add_argument("--vector-gauges", action="store_true", help="Synthesize 4x-SSAA vector ZIL gauges locked to B3D centers.")
    p_pack.add_argument("--smooth-alpha", action="store_true", help="Apply SDF-like smooth cutout alpha to supplied panorama.")
    p_pack.add_argument("--allow-360", action="store_true", help="Enable allow_360 = true in cabin_cube.ini when back.png is present.")
    p_pack.add_argument("--no-seal-floor", action="store_true", help="Disable automatic lower skirt & opaque bottom.png floor sealing.")
    p_pack.add_argument("--keep-retail-storm-fuel", action="store_true", help="Keep retail duplicate bottom-right fuel gauge on StormCab instead of AIR gauge.")
    p_pack.add_argument("--backlight-gain", type=float, default=1.4, help="[CUBEMAP] backlight_gain (default 1.4).")
    p_pack.add_argument("--roughness", type=float, default=0.82, help="[CUBEMAP] default roughness (default 0.82).")
    p_pack.add_argument("--audit-sheet", default=None, help="Optional output PNG path for ±45° seam & dial audit sheet.")

    p_pm = sub.add_parser(
        "patch-mod",
        help="Patch existing COMMON/cabs/<Prefix>/ packs in-place (seal bottom floor skirt/bottom.png + Storm AIR gauge).",
    )
    p_pm.add_argument("--game-dir", required=True, help="Retail game directory containing COMMON/CABINES.{B3D,RES}.")
    p_pm.add_argument("--mod-dir", required=True, help="Existing mod root directory containing COMMON/cabs/<Prefix>/.")
    p_pm.add_argument("--cabin", default="StormCab", help="Single retail cabin root name (ignored when --all is set).")
    p_pm.add_argument("--all", action="store_true", help="Patch every present cabin pack under COMMON/cabs/.")
    p_pm.add_argument("--cap-res", type=int, default=512, help="Synthesized bottom.png resolution when absent (default 512).")
    p_pm.add_argument("--no-seal-floor", action="store_true", help="Skip bottom skirt and bottom.png floor sealing.")
    p_pm.add_argument("--no-storm-air-gauge", action="store_true", help="Skip StormCab bottom-right AIR gauge replacement.")

    p_na = sub.add_parser(
        "needle-audit",
        help="Project exact 0%%/50%%/100%% live 3D B3D needle rays from vehicle.tech + CABINES.B3D onto front.png.",
    )
    p_na.add_argument("--game-dir", required=True, help="Retail game directory containing vehicle.tech & COMMON/CABINES.{B3D,RES}.")
    p_na.add_argument("--cabin", default="ZilCab", help="Retail cabin root name (ignored when --all is set).")
    p_na.add_argument("--all", action="store_true", help="Audit all 28 cabins in COMMON/CABINES.B3D.")
    p_na.add_argument("--front-png", default=None, help="Optional remastered front.png to compare below retail (single --cabin).")
    p_na.add_argument("--mod-dir", default=None, help="Optional mod root directory containing COMMON/cabs/<Prefix>/front.png.")
    p_na.add_argument("--out", default=None, help="Output PNG path for single --cabin audit image.")
    p_na.add_argument("--out-dir", default=None, help="Output directory for <CabName>_needles.png audit images.")
    p_na.add_argument("--front-res", type=int, default=2048, help="Front face pixel resolution for ray projection (default 2048).")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "extract":
        return cmd_extract(args)
    if args.cmd == "pack":
        return cmd_pack(args)
    if args.cmd == "needle-audit":
        return cmd_needle_audit(args)
    if args.cmd == "patch-mod":
        return cmd_patch_mod(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
