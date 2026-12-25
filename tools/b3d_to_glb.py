#!/usr/bin/env python3
"""Pure-Python exporter for Hard Truck 2 retail cabins (CABINES.B3D) and exterior trucks (TRUCKS.B3D) to glTF 2.0 (.glb).

Exports any named retail cabin or exterior vehicle at exact 1:1 metric scale into a
Blender-ready binary .glb (Y-up via C^T = R_x(-90 deg) so OpenKOR's glTF loader
C = R_x(+90 deg) round-trips every vertex and animation pivot to exact retail OpenKOR Z-up coordinates).

Usage:
  uv run python tools/b3d_to_glb.py --game-dir /path/to/game --list
  uv run python tools/b3d_to_glb.py --game-dir /path/to/game --cabin ZilCab -o ZilCab.glb
  uv run python tools/b3d_to_glb.py --game-dir /path/to/game --list-trucks
  uv run python tools/b3d_to_glb.py --game-dir /path/to/game --truck Zil -o zil_exterior_ref.glb
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TAG_STREAM_BEGIN = 111
TAG_STREAM_END = 222
TAG_NODE_BEGIN = 333
TAG_SLOT_NEXT = 444
TAG_NODE_END = 555


def decode_cp1251(raw: bytes) -> str:
    end = raw.find(b"\x00")
    if end >= 0:
        raw = raw[:end]
    return raw.decode("cp1251", errors="replace")


class BinReader:
    __slots__ = ("data", "pos", "length")

    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos
        self.length = len(data)

    def remaining(self) -> int:
        return self.length - self.pos

    def read_bytes(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.length:
            raise ValueError(f"Unexpected EOF reading {n} bytes at {self.pos}")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str) -> Tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read_bytes(sz))

    def i32(self) -> int:
        return self.unpack("<i")[0]

    def u32(self) -> int:
        return self.unpack("<I")[0]

    def f32(self) -> float:
        return self.unpack("<f")[0]

    def f64(self) -> float:
        return self.unpack("<d")[0]

    def name32(self) -> str:
        return decode_cp1251(self.read_bytes(32))

    def f32s(self, n: int) -> Tuple[float, ...]:
        return self.unpack(f"<{n}f")

    def i32s(self, n: int) -> Tuple[int, ...]:
        return self.unpack(f"<{n}i")


# ---------------------------------------------------------------------------
# Minimal pure-Python PNG encoder (stdlib zlib, zero external deps required)
# ---------------------------------------------------------------------------


def encode_rgba_png(width: int, height: int, rgba: bytes) -> bytes:
    if len(rgba) != width * height * 4:
        raise ValueError("RGBA buffer size mismatch")

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    stride = width * 4
    raw = bytearray((stride + 1) * height)
    dst = 0
    for y in range(height):
        raw[dst] = 0  # Filter type 0 (None)
        dst += 1
        src = y * stride
        raw[dst : dst + stride] = rgba[src : src + stride]
        dst += stride

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


# ---------------------------------------------------------------------------
# Retail .PLM / .TXR / .RES parsing
# ---------------------------------------------------------------------------


def rgb565_to_rgb888(px: int) -> Tuple[int, int, int]:
    r5 = (px >> 11) & 0x1F
    g6 = (px >> 5) & 0x3F
    b5 = px & 0x1F
    return ((r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2))


def rgb888_to_rgb565(r: int, g: int, b: int) -> int:
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)


def parse_plm_palette(data: bytes) -> Optional[List[Tuple[int, int, int]]]:
    if len(data) < 8 or data[:4] != b"PLM\x00":
        return None
    pos = 8
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4]
        sz = struct.unpack_from("<I", data, pos + 4)[0]
        pos += 8
        if pos + sz > len(data):
            break
        if tag == b"PALT" and sz >= 768:
            pal: List[Tuple[int, int, int]] = []
            for i in range(256):
                pal.append((data[pos + i * 3], data[pos + i * 3 + 1], data[pos + i * 3 + 2]))
            return pal
        pos += (sz + 3) & ~3
    return None


def dilate_transparent_edges(rgba: bytearray, w: int, h: int) -> None:
    if w <= 1 or h <= 1:
        return
    count = w * h
    mask = bytearray(count)
    any_zero = False
    any_opaque = False
    for i in range(count):
        v = 1 if rgba[i * 4 + 3] != 0 else 0
        mask[i] = v
        if v:
            any_opaque = True
        else:
            any_zero = True
    if not any_zero or not any_opaque:
        return
    for p in range(2):
        src_mask = 1 if p == 0 else 3
        scratch = bytearray(rgba)
        changed = False
        for y in range(h):
            y0 = max(0, y - 1)
            y1 = min(h - 1, y + 1)
            for x in range(w):
                idx = y * w + x
                if mask[idx] & src_mask:
                    continue
                x0 = max(0, x - 1)
                x1 = min(w - 1, x + 1)
                sr = sg = sb = n = 0
                for ny in range(y0, y1 + 1):
                    row = ny * w
                    for nx in range(x0, x1 + 1):
                        nidx = row + nx
                        if mask[nidx] & src_mask:
                            off = nidx * 4
                            sr += rgba[off]
                            sg += rgba[off + 1]
                            sb += rgba[off + 2]
                            n += 1
                if n > 0:
                    off = idx * 4
                    half = n // 2
                    scratch[off] = (sr + half) // n
                    scratch[off + 1] = (sg + half) // n
                    scratch[off + 2] = (sb + half) // n
                    scratch[off + 3] = 0
                    if p == 0:
                        mask[idx] |= 2
                    changed = True
        rgba[:] = scratch
        if not changed:
            break


def decode_txr_rgba8(
    data: bytes,
    *,
    color_key_rgb565: Optional[int] = None,
    fallback_palette: Optional[List[Tuple[int, int, int]]] = None,
) -> Tuple[int, int, bytes, bool]:
    """Decode retail .txr / .tga into top-down RGBA8 + has_alpha flag."""
    if len(data) < 18:
        raise ValueError("TXR buffer shorter than TGA header")
    (
        id_len,
        cmap_type,
        image_type,
        cmap_first,
        cmap_len,
        cmap_bits,
        _x_orig,
        _y_orig,
        width,
        height,
        bpp,
        desc,
    ) = struct.unpack_from("<BBBHHBHHHHBB", data, 0)
    if width == 0 or height == 0:
        raise ValueError(f"Zero TXR dimensions {width}x{height}")

    pos = 18
    id_bytes = data[pos : pos + id_len]
    pos += id_len

    pfrm_fmt: Optional[str] = None
    if len(id_bytes) >= 12 and id_bytes[:4] == b"LOFF":
        loff_size, loff_off = struct.unpack_from("<II", id_bytes, 4)
        if loff_size == 4 and loff_off <= len(data):
            cpos = loff_off
            for _ in range(64):
                if cpos + 8 > len(data):
                    break
                tag = data[cpos : cpos + 4]
                csz = struct.unpack_from("<I", data, cpos + 4)[0]
                cpos += 8
                if tag == b"ENDR" or cpos + csz > len(data):
                    break
                if tag == b"PFRM" and csz >= 16:
                    r_m, g_m, b_m, a_m = struct.unpack_from("<IIII", data, cpos)
                    if (r_m, g_m, b_m, a_m) == (0xF800, 0x07E0, 0x001F, 0):
                        pfrm_fmt = "rgb565"
                    elif (r_m, g_m, b_m, a_m) == (0x7C00, 0x03E0, 0x001F, 0):
                        pfrm_fmt = "rgb555"
                    elif (r_m, g_m, b_m, a_m) == (0x0F00, 0x00F0, 0x000F, 0xF000):
                        pfrm_fmt = "argb4444"
                    elif (r_m, g_m, b_m, a_m) == (0x00FF0000, 0x0000FF00, 0x000000FF, 0):
                        pfrm_fmt = "xrgb8888"
                    elif (r_m, g_m, b_m, a_m) == (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000):
                        pfrm_fmt = "argb8888"
                cpos += (csz + 3) & ~3

    palette: Optional[List[Tuple[int, int, int]]] = None
    if cmap_type == 1 and cmap_len > 0:
        cbytes = (cmap_bits + 7) // 8
        pal = [(0, 0, 0)] * 256
        for i in range(cmap_len):
            idx = cmap_first + i
            if idx < 256 and pos + cbytes <= len(data):
                if cbytes >= 3:
                    b, g, r = data[pos], data[pos + 1], data[pos + 2]
                    pal[idx] = (r, g, b)
            pos += cbytes
        palette = pal
    elif fallback_palette is not None:
        palette = fallback_palette

    if pfrm_fmt is not None:
        fmt = pfrm_fmt
    elif image_type in (1, 9) and bpp == 8:
        fmt = "index8"
    elif bpp == 16:
        fmt = "rgb555"
    elif bpp == 24:
        fmt = "bgr888"
    elif bpp == 32:
        fmt = "argb8888"
    else:
        raise ValueError(f"Unsupported TXR format type={image_type} bpp={bpp}")

    src_bpp = 1 if fmt == "index8" else (2 if fmt in ("rgb565", "rgb555", "argb4444") else (3 if fmt == "bgr888" else 4))
    pixel_count = width * height
    if image_type in (9, 10, 11):
        raw_px = bytearray(pixel_count * src_bpp)
        out_p = 0
        while out_p < pixel_count and pos < len(data):
            hdr = data[pos]
            pos += 1
            cnt = (hdr & 0x7F) + 1
            if hdr & 0x80:
                val = data[pos : pos + src_bpp]
                pos += src_bpp
                for _ in range(cnt):
                    if out_p >= pixel_count:
                        break
                    raw_px[out_p * src_bpp : (out_p + 1) * src_bpp] = val
                    out_p += 1
            else:
                nbytes = cnt * src_bpp
                chunk_bytes = data[pos : pos + nbytes]
                pos += nbytes
                take = min(cnt, pixel_count - out_p)
                raw_px[out_p * src_bpp : (out_p + take) * src_bpp] = chunk_bytes[: take * src_bpp]
                out_p += take
        px_data = bytes(raw_px)
    else:
        px_data = data[pos : pos + pixel_count * src_bpp]

    top_down = (desc & 0x20) != 0
    rgba = bytearray(pixel_count * 4)
    has_alpha = fmt in ("argb4444", "argb8888") or (color_key_rgb565 is not None)
    key15 = (
        ((color_key_rgb565 & 0xFFC0) >> 1) | (color_key_rgb565 & 0x001F)
        if color_key_rgb565 is not None
        else None
    )

    for y in range(height):
        src_y = y if top_down else (height - 1 - y)
        for x in range(width):
            si = src_y * width + x
            di = (y * width + x) * 4
            if fmt == "index8":
                idx = px_data[si] if si < len(px_data) else 0
                if palette is not None:
                    r, g, b = palette[idx]
                    if color_key_rgb565 is not None and rgb888_to_rgb565(r, g, b) == color_key_rgb565:
                        rgba[di : di + 4] = b"\x00\x00\x00\x00"
                    else:
                        rgba[di : di + 4] = bytes((r, g, b, 255))
                else:
                    rgba[di : di + 4] = bytes((idx, idx, idx, 255))
            elif fmt == "rgb565":
                p = struct.unpack_from("<H", px_data, si * 2)[0]
                if color_key_rgb565 is not None and p == color_key_rgb565:
                    rgba[di : di + 4] = b"\x00\x00\x00\x00"
                else:
                    r, g, b = rgb565_to_rgb888(p)
                    rgba[di : di + 4] = bytes((r, g, b, 255))
            elif fmt == "rgb555":
                p = struct.unpack_from("<H", px_data, si * 2)[0]
                if key15 is not None and (p & 0x7FFF) == key15:
                    rgba[di : di + 4] = b"\x00\x00\x00\x00"
                else:
                    r5 = (p >> 10) & 0x1F
                    g5 = (p >> 5) & 0x1F
                    b5 = p & 0x1F
                    rgba[di : di + 4] = bytes(
                        ((r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2), 255)
                    )
            elif fmt == "argb4444":
                p = struct.unpack_from("<H", px_data, si * 2)[0]
                a = ((p >> 12) & 0xF) * 17
                r = ((p >> 8) & 0xF) * 17
                g = ((p >> 4) & 0xF) * 17
                b = (p & 0xF) * 17
                rgba[di : di + 4] = bytes((r, g, b, a))
            elif fmt == "bgr888":
                b, g, r = px_data[si * 3], px_data[si * 3 + 1], px_data[si * 3 + 2]
                if color_key_rgb565 is not None and rgb888_to_rgb565(r, g, b) == color_key_rgb565:
                    rgba[di : di + 4] = b"\x00\x00\x00\x00"
                else:
                    rgba[di : di + 4] = bytes((r, g, b, 255))
            elif fmt == "xrgb8888":
                b, g, r = px_data[si * 4], px_data[si * 4 + 1], px_data[si * 4 + 2]
                if color_key_rgb565 is not None and rgb888_to_rgb565(r, g, b) == color_key_rgb565:
                    rgba[di : di + 4] = b"\x00\x00\x00\x00"
                else:
                    rgba[di : di + 4] = bytes((r, g, b, 255))
            else:  # argb8888
                b, g, r, a = (
                    px_data[si * 4],
                    px_data[si * 4 + 1],
                    px_data[si * 4 + 2],
                    px_data[si * 4 + 3],
                )
                rgba[di : di + 4] = bytes((r, g, b, a))

    if has_alpha:
        dilate_transparent_edges(rgba, width, height)
    return width, height, bytes(rgba), has_alpha


@dataclass
class ResMaterial:
    name: str
    tex_idx: int = -1
    has_tex: bool = False
    is_ttx: bool = False
    is_transp: bool = False
    alpha: float = 0.0
    col_idx: int = 0
    raw_spec: str = ""


@dataclass
class SceneResPack:
    textures: List[Tuple[str, Optional[bytes]]] = field(default_factory=list)
    materials: List[ResMaterial] = field(default_factory=list)
    palettes: List[Tuple[str, Optional[bytes]]] = field(default_factory=list)


def parse_scene_res(data: bytes) -> SceneResPack:
    is_binary = b"\x00" in data[: min(len(data), 1024)]
    pos = 0
    n_bytes = len(data)

    def next_line() -> Optional[str]:
        nonlocal pos
        while pos < n_bytes:
            if is_binary:
                end = data.find(b"\x00", pos)
                if end < 0:
                    end = n_bytes
                raw = data[pos:end]
                pos = end + 1
            else:
                end = data.find(b"\n", pos)
                if end < 0:
                    end = n_bytes
                raw = data[pos:end].rstrip(b"\r")
                pos = end + 1
            text = raw.decode("cp1251", errors="replace").strip()
            if text:
                return text
        return None

    def read_payload() -> Optional[bytes]:
        nonlocal pos
        if not is_binary:
            return None
        if pos + 4 > n_bytes:
            return None
        sz = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        if sz < 0 or pos + sz > n_bytes:
            raise ValueError(f"Invalid RES payload size {sz} at {pos - 4}")
        blob = data[pos : pos + sz]
        pos += sz
        return blob

    pack = SceneResPack()
    while True:
        line = next_line()
        if line is None:
            break
        parts = line.split()
        key = parts[0]
        cnt = int(parts[1]) if len(parts) > 1 else 0
        if key in ("COLORS", "EFFECTS", "SOUNDS"):
            for _ in range(cnt):
                next_line()
        elif key in ("SOUNDFILES", "MASKFILES", "BACKFILES"):
            for _ in range(cnt):
                next_line()
                read_payload()
        elif key == "PALETTEFILES":
            for _ in range(cnt):
                ln = next_line() or ""
                name = ln.split()[0] if ln.split() else ""
                pack.palettes.append((name, read_payload()))
        elif key == "TEXTUREFILES":
            for _ in range(cnt):
                ln = next_line() or ""
                name = ln.split()[0] if ln.split() else ""
                pack.textures.append((name, read_payload()))
        elif key == "MATERIALS":
            for _ in range(cnt):
                ln = next_line() or ""
                toks = ln.replace('"', " ").split()
                if not toks:
                    continue
                mat = ResMaterial(name=toks[0], raw_spec=ln)
                i = 1
                while i < len(toks):
                    t = toks[i]
                    if t in ("tex", "ttx", "itx") and i + 1 < len(toks):
                        mat.has_tex = True
                        mat.is_ttx = t == "ttx"
                        try:
                            mat.tex_idx = int(toks[i + 1]) - 1
                        except ValueError:
                            pass
                        i += 2
                    elif t == "transp" and i + 1 < len(toks):
                        mat.is_transp = True
                        try:
                            mat.alpha = float(toks[i + 1])
                        except ValueError:
                            pass
                        i += 2
                    elif t == "col" and i + 1 < len(toks):
                        try:
                            mat.col_idx = int(toks[i + 1]) - 1
                        except ValueError:
                            pass
                        i += 2
                    else:
                        i += 1
                pack.materials.append(mat)
        else:
            raise ValueError(f"Unknown RES section '{key}'")
    return pack


# ---------------------------------------------------------------------------
# Retail .B3D parser
# ---------------------------------------------------------------------------


@dataclass
class B3dVertex:
    pos: Tuple[float, float, float]
    uv: Tuple[float, float]
    extra_uvs: List[Tuple[float, float]] = field(default_factory=list)
    normal: Optional[Tuple[float, float, float]] = None


@dataclass
class B3dFaceVert:
    index: int
    uvs: List[Tuple[float, float]]
    normal: Optional[Tuple[float, float, float]]


@dataclass
class B3dFace:
    mat_idx: int
    verts: List[B3dFaceVert]
    is_strip: bool = False


@dataclass
class B3dNode:
    name: str
    kind: int
    data: Dict[str, Any] = field(default_factory=dict)
    slots: List[List["B3dNode"]] = field(default_factory=list)


def _read_ints3(r: BinReader) -> None:
    r.i32()
    r.i32()
    c = r.i32()
    r.read_bytes(c * 4)


def _read_shape(r: BinReader, vol_kind: int, wall_count: int = 0) -> None:
    if vol_kind == 0:
        return
    if vol_kind in (1, 2, 5):
        r.read_bytes(16)
    elif vol_kind in (3, 4):
        r.read_bytes(32)
    elif vol_kind == 6:
        pc = r.i32()
        for _ in range(pc):
            vc = r.i32()
            r.read_bytes(vc * 12)
    elif vol_kind == 7:
        r.read_bytes(wall_count * 12)
    else:
        raise ValueError(f"Unknown B3D shape kind {vol_kind}")


def _read_vertex_keys(r: BinReader, has_key_kind: bool) -> List[B3dVertex]:
    raw_kk = r.i32() if has_key_kind else 0
    extra_uvs = raw_kk >> 8
    vkind = raw_kk & 0xFF
    n = r.i32()
    out: List[B3dVertex] = []
    for _ in range(n):
        pos = r.f32s(3)
        uv = r.f32s(2)
        euv = [r.f32s(2) for _ in range(extra_uvs)]
        normal = None
        if vkind in (1, 2):
            normal = r.f32s(3)
        elif vkind == 3:
            r.f32()
        out.append(B3dVertex(pos=pos, uv=uv, extra_uvs=euv, normal=normal))
    return out


def _read_poly_face(r: BinReader) -> B3dFace:
    raw_flags = r.u32()
    _intensity = r.f32()
    _detail_thresh = r.i32()
    aux_idx = r.i32()
    vc = r.i32()
    fl = raw_flags ^ 1
    has_uv = (fl & 2) != 0
    uv_pairs = (((fl >> 8) & 0xFF) + 1) if has_uv else 0
    has_normal = (fl & 16) != 0 and (fl & 32) != 0 and (fl & 1) != 0
    has_int = (fl & 16) != 0 and (fl & 32) != 0 and (fl & 1) == 0
    verts: List[B3dFaceVert] = []
    for _ in range(vc):
        idx = r.i32()
        uvs = [r.f32s(2) for _ in range(uv_pairs)]
        normal = r.f32s(3) if has_normal else None
        if has_int:
            r.f32()
        verts.append(B3dFaceVert(index=idx, uvs=uvs, normal=normal))
    # Retail B3D `Face_Read`: `aux_idx` is the cluster material index (`mat_idx` is detail threshold 32767),
    # and `(raw_flags & 128) != 0` selects D3D7 TriangleStrip vs TriangleFan.
    return B3dFace(mat_idx=aux_idx, verts=verts, is_strip=(raw_flags & 128) != 0)


def _read_flat_face(r: BinReader) -> None:
    raw_flags = r.u32()
    r.f32()
    r.i32()
    r.i32()
    vc = r.i32()
    has_uv = (raw_flags & 2) != 0
    uv_pairs = (((raw_flags >> 8) & 0xFF) + 1) if has_uv else 0
    r.read_bytes(vc * (8 + uv_pairs * 8))


def _read_children(r: BinReader, slot_count: int, skip_slot_1: bool) -> List[List[B3dNode]]:
    remaining = r.i32()
    slots: List[List[B3dNode]] = []
    for s in range(slot_count):
        children: List[B3dNode] = []
        if skip_slot_1 and s == 1:
            slots.append(children)
            continue
        while True:
            if remaining == 0 and s == slot_count - 1:
                break
            tag = r.i32()
            if tag == TAG_SLOT_NEXT:
                break
            if tag != TAG_NODE_BEGIN:
                raise ValueError(f"Expected 333 or 444 in B3D children, got {tag} at {r.pos - 4}")
            child = _read_node(r, allow_top_only=False)
            remaining -= 1
            end_tag = r.i32()
            if end_tag != TAG_NODE_END:
                raise ValueError(f"Expected 555 end tag, got {end_tag} at {r.pos - 4}")
            if child is not None:
                children.append(child)
        slots.append(children)
    if remaining != 0:
        raise ValueError(f"B3D child count mismatch: {remaining} left")
    return slots


def _read_node(r: BinReader, *, allow_top_only: bool) -> Optional[B3dNode]:
    raw_name = r.read_bytes(32)
    name = decode_cp1251(raw_name)
    kind = r.u32()
    if kind == 0:
        r.read_bytes(44)
        return None
    if kind == 1:
        r.read_bytes(64)
        return None

    data: Dict[str, Any] = {}
    child_spec: Optional[Tuple[int, bool]] = None

    if kind == 2:
        r.read_bytes(32)
        child_spec = (3, True)
    elif kind == 3:
        r.read_bytes(16)
        child_spec = (1, False)
    elif kind == 4:
        r.read_bytes(16)
        data["world_ref"] = r.name32()
        data["hit_ref"] = r.name32()
        child_spec = (1, False)
    elif kind == 5:
        r.read_bytes(16)
        data["target_ref"] = r.name32()
        child_spec = (1, False)
    elif kind in (6, 36):
        r.read_bytes(16)
        data["world_ref"] = r.name32()
        data["hit_ref"] = r.name32()
        data["vertices"] = _read_vertex_keys(r, kind == 36)
        child_spec = (1, False)
    elif kind in (7, 37):
        r.read_bytes(16)
        data["hit_ref"] = r.name32()
        data["vertices"] = _read_vertex_keys(r, kind == 37)
        child_spec = (1, False)
    elif kind in (8, 35):
        r.read_bytes(16)
        mesh_kind = (r.i32() & 0xFFFF) if kind == 35 else 0
        mesh_mat = r.i32() if kind == 35 else 0
        fc = r.i32()
        faces: List[B3dFace] = []
        if mesh_kind == 3:
            for _ in range(fc):
                _fl = r.u32()
                _ts = r.f32()
                _detail = r.i32()
                _aux = r.i32()
                _vc = r.i32()
                i0, i1, i2 = r.i32s(3)
                faces.append(
                    B3dFace(
                        mat_idx=mesh_mat,
                        verts=[
                            B3dFaceVert(i0, [], None),
                            B3dFaceVert(i1, [], None),
                            B3dFaceVert(i2, [], None),
                        ],
                    )
                )
        else:
            for _ in range(fc):
                f = _read_poly_face(r)
                if kind == 35 and (f.mat_idx < 0 or f.mat_idx == 32767):
                    f.mat_idx = mesh_mat
                faces.append(f)
        data["faces"] = faces
    elif kind in (9, 10, 11, 22):
        r.read_bytes(16)
        vk = 5 if kind in (9, 22) else (1 if kind == 10 else 3)
        _read_shape(r, vk)
        child_spec = (2, False)
    elif kind in (12, 13, 14, 15, 16, 17, 20, 23):
        vk = {12: 5, 13: 0, 14: 1, 15: 2, 16: 3, 17: 4, 20: 7, 23: 6}[kind]
        if vk in (6, 7):
            wc = 0
            if vk == 7:
                r.read_bytes(16)
                wc = r.i32()
            _read_ints3(r)
            _read_shape(r, vk, wc)
        else:
            r.read_bytes(16)
            _read_shape(r, vk)
            _read_ints3(r)
    elif kind == 18:
        r.read_bytes(16)
        data["transform_ref"] = r.name32()
        data["target_ref"] = r.name32()
    elif kind == 19:
        child_spec = (1, False)
    elif kind == 21:
        r.read_bytes(16)
        sc = r.i32()
        init_idx = r.i32()
        data["initial_index"] = init_idx
        if raw_name[:5] == b"refer":
            data["refer_target"] = decode_cp1251(raw_name[6:])
        child_spec = (sc, False)
    elif kind == 24:
        data["mat"] = r.f32s(12)
        data["mode_flag"] = r.i32()
        child_spec = (1, False)
    elif kind == 25:
        r.read_bytes(12 + 32 + 44)
    elif kind == 26:
        r.read_bytes(16 + 36)
        child_spec = (1, False)
    elif kind == 27:
        r.read_bytes(16 + 4 + 12 + 4)
    elif kind == 28:
        r.read_bytes(16 + 12)
        fc = r.i32()
        for _ in range(fc):
            _read_flat_face(r)
    elif kind == 29:
        r.read_bytes(16)
        n = r.i32()
        r.read_bytes(4 + 16 + n * 4)
        child_spec = (n, False)
    elif kind == 30:
        r.read_bytes(16 + 32 + 24)
    elif kind == 31:
        r.read_bytes(16)
        c = r.i32()
        r.read_bytes(16 + 4 + 12 + c * 8)
    elif kind == 33:
        # sphere(16) + i136(4) + disabled(4) + light_kind(4) + pos(12) + dir(12)
        # + color(16) + inner(4) + outer(4) + extra(12) = 88 bytes
        r.read_bytes(16 + 12 + 40 + 20)
        child_spec = (1, False)
    elif kind == 34:
        r.read_bytes(16)
        _skipped = r.i32()
        c = r.i32()
        r.read_bytes(c * 16)
    elif kind == 39:
        # sphere(16) + d72(4) + skipped(4) + d56(4) + d64(4) + i96(4) = 36 bytes
        r.read_bytes(16 + 20)
        child_spec = (1, False)
    elif kind == 40:
        r.read_bytes(16 + 64)
        _read_ints3(r)
    elif kind == 41:
        r.read_bytes(16 + 32)
        c = r.i32()
        r.read_bytes(c * 4)
        child_spec = (1, False)
    else:
        raise ValueError(f"Unsupported B3D node kind {kind} at {r.pos - 4}")

    node = B3dNode(name=name, kind=kind, data=data)
    if child_spec is not None:
        node.slots = _read_children(r, child_spec[0], child_spec[1])
    return node


def parse_b3d(data: bytes) -> Tuple[List[str], List[B3dNode]]:
    r = BinReader(data)
    if r.read_bytes(4) != b"b3d\x00":
        raise ValueError("Invalid B3D magic")
    _file_size = r.i32()
    mat_off = r.i32()
    _mat_sz = r.i32()
    node_off = r.i32()
    _node_sz = r.i32()

    materials: List[str] = []
    if mat_off > 0:
        mr = BinReader(data, mat_off * 4)
        mc = mr.i32()
        for _ in range(mc):
            materials.append(mr.name32())

    nodes: List[B3dNode] = []
    if node_off > 0:
        nr = BinReader(data, node_off * 4)
        if nr.i32() != TAG_STREAM_BEGIN:
            raise ValueError("Missing B3D stream begin tag 111")
        while True:
            tag = nr.i32()
            if tag == TAG_SLOT_NEXT:
                continue
            if tag == TAG_STREAM_END:
                break
            if tag != TAG_NODE_BEGIN:
                raise ValueError(f"Unexpected top-level B3D tag {tag}")
            nd = _read_node(nr, allow_top_only=True)
            if nr.i32() != TAG_NODE_END:
                raise ValueError("Missing B3D node end tag 555")
            if nd is not None:
                nodes.append(nd)
    return materials, nodes


# ---------------------------------------------------------------------------
# Coordinate conversion (OpenKOR Z-up -> glTF 2.0 Y-up via C^T = R_x(-90 deg))
# ---------------------------------------------------------------------------


def zup_to_gltf_vec(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    # C^T = R_x(-90 deg): (x, y, z)_zup -> (x, z, -y)_gltf
    return (v[0], v[2], -v[1])


def mat4_mul_col(a: Sequence[float], b: Sequence[float]) -> List[float]:
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = sum(a[k * 4 + row] * b[col * 4 + k] for k in range(4))
    return out


# Column-major R_x(+90 deg) (C) and R_x(-90 deg) (C^T).
C_COL = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, -1.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]
CT_COL = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, -1.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]


def b3d_mat12_mul(a: Sequence[float], b: Sequence[float]) -> List[float]:
    """Row-vector affine multiply matching OpenKOR `Mat3x4::mul_mat` (`a * b`)."""
    # Row i of (a * b) = a_row_i * b_3x3; translation = a_t * b_3x3 + b_t.
    out = [0.0] * 12
    for row in range(3):
        ax, ay, az = a[row * 3], a[row * 3 + 1], a[row * 3 + 2]
        out[row * 3 + 0] = ax * b[0] + ay * b[3] + az * b[6]
        out[row * 3 + 1] = ax * b[1] + ay * b[4] + az * b[7]
        out[row * 3 + 2] = ax * b[2] + ay * b[5] + az * b[8]
    tx, ty, tz = a[9], a[10], a[11]
    out[9] = tx * b[0] + ty * b[3] + tz * b[6] + b[9]
    out[10] = tx * b[1] + ty * b[4] + tz * b[7] + b[10]
    out[11] = tx * b[2] + ty * b[5] + tz * b[8] + b[11]
    return out


def fix_degenerate_b3d_mat12(m: Sequence[float]) -> List[float]:
    """Repairs degenerate planar zero-axis rows (e.g. `ZilGlassSpace` r1=(0,0,0)) so glTF/Blender
    matrices stay non-singular while keeping every in-plane vertex transform bit-identical."""
    out = list(m)
    r0 = (out[0], out[1], out[2])
    r1 = (out[3], out[4], out[5])
    r2 = (out[6], out[7], out[8])
    l0 = math.sqrt(r0[0] ** 2 + r0[1] ** 2 + r0[2] ** 2)
    l1 = math.sqrt(r1[0] ** 2 + r1[1] ** 2 + r1[2] ** 2)
    l2 = math.sqrt(r2[0] ** 2 + r2[1] ** 2 + r2[2] ** 2)
    if l1 < 1e-6 and l0 > 1e-6 and l2 > 1e-6:
        # r1 = normalize(r2 x r0) so right-handed (r0, r1, r2) has det > 0.
        cx = r2[1] * r0[2] - r2[2] * r0[1]
        cy = r2[2] * r0[0] - r2[0] * r0[2]
        cz = r2[0] * r0[1] - r2[1] * r0[0]
        cl = math.sqrt(cx * cx + cy * cy + cz * cz)
        if cl > 1e-6:
            out[3], out[4], out[5] = cx / cl, cy / cl, cz / cl
    return out


def b3d_mat12_to_gltf_col(m: Sequence[float]) -> List[float]:
    # B3D Mat3x4 row-vector -> OpenKOR Z-up column-major 4x4, then C^T * M_zup * C.
    mf = fix_degenerate_b3d_mat12(m)
    mz = [
        mf[0], mf[1], mf[2], 0.0,
        mf[3], mf[4], mf[5], 0.0,
        mf[6], mf[7], mf[8], 0.0,
        mf[9], mf[10], mf[11], 1.0,
    ]
    return mat4_mul_col(mat4_mul_col(CT_COL, mz), C_COL)


def is_identity_mat4(m: Sequence[float], eps: float = 1e-6) -> bool:
    ident = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    return all(abs(a - b) <= eps for a, b in zip(m, ident))


# ---------------------------------------------------------------------------
# Cabin hierarchy extraction & glTF 2.0 / .glb builder
# ---------------------------------------------------------------------------


def index_all_nodes(nodes: List[B3dNode]) -> Tuple[Dict[str, B3dNode], Dict[str, List[float]]]:
    """Indexes every named node and computes composed world-space `kind 24` matrices."""
    out: Dict[str, B3dNode] = {}
    mats: Dict[str, List[float]] = {}
    ident = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    def walk(n: B3dNode, parent_mat: List[float]) -> None:
        cur_mat = parent_mat
        if n.kind == 24:
            cur_mat = b3d_mat12_mul(n.data["mat"], parent_mat)
            if n.name and n.name not in mats:
                mats[n.name] = cur_mat
                mats[n.name.lower()] = cur_mat
        if n.name and n.name not in out:
            out[n.name] = n
            out[n.name.lower()] = n
        for slot in n.slots:
            for ch in slot:
                walk(ch, cur_mat)

    for nd in nodes:
        walk(nd, ident)
    return out, mats


def canonical_cabin_node_name(raw_name: str, cab_prefix: str) -> str:
    low = raw_name.lower()
    pref = cab_prefix.lower()
    if low in (f"{pref}rule", f"{pref}rulespace") or low.endswith("rulespace"):
        return "Wheel"
    if low in (f"{pref}speed", f"{pref}speedspace") or low.endswith("speedspace"):
        return "Speed"
    if low in (f"{pref}tacho", f"{pref}tachospace") or low.endswith("tachospace"):
        return "Tacho"
    if low in (f"{pref}fuelarrow", f"{pref}fuelarrowspace") or low.endswith("fuelarrowspace"):
        return "Fuel"
    if low in ("wiperspace", "refer_wiperspace", f"{pref}w0space") or low.endswith("w0space"):
        return "Wiper0"
    if low in ("wiper1space", "refer_wiper1space", f"{pref}w1space") or low.endswith("w1space"):
        return "Wiper1"
    if low in ("wiper2space", "refer_wiper2space", f"{pref}w2space") or low.endswith("w2space"):
        return "Wiper2"
    if low in ("glasskey", "refer_glasskey", f"{pref}glassspace") or low.endswith("glassspace"):
        return "Glass"
    if low in ("rd_key", "refer_rd_key", f"{pref}rdspace") or low.endswith("rdspace"):
        return "Radar"
    return raw_name


def compute_face_normal(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln > 1e-8:
        return (nx / ln, ny / ln, nz / ln)
    return (0.0, 1.0, 0.0)


@dataclass
class PrimAccum:
    positions: List[Tuple[float, float, float]] = field(default_factory=list)
    normals: List[Tuple[float, float, float]] = field(default_factory=list)
    uv0s: List[Tuple[float, float]] = field(default_factory=list)
    uv1s: List[Tuple[float, float]] = field(default_factory=list)
    has_uv1: bool = False
    indices: List[int] = field(default_factory=list)


@dataclass
class ExportNode:
    name: str
    matrix_gltf: Optional[List[float]] = None
    prims_by_mat: Dict[int, PrimAccum] = field(default_factory=dict)
    children: List["ExportNode"] = field(default_factory=list)


def extract_cabin_tree(
    root: B3dNode,
    cab_prefix: str,
    name_map: Dict[str, B3dNode],
    mat_map: Dict[str, List[float]],
    *,
    is_exterior: bool = False,
) -> ExportNode:
    """Walks a retail cabin or exterior truck subtree, resolving kind 4/18/21/29/36 nodes."""

    def lookup_mat(ref: str) -> Optional[List[float]]:
        if not ref:
            return None
        m12 = mat_map.get(ref) or mat_map.get(ref.lower())
        if m12 is None:
            return None
        mg = b3d_mat12_to_gltf_col(m12)
        return None if is_identity_mat4(mg) else mg

    def visit(
        node: B3dNode,
        vpool: List[B3dVertex],
        visited_links: Tuple[str, ...],
        force_name: Optional[str] = None,
    ) -> Optional[ExportNode]:
        cur_pool = node.data.get("vertices", vpool) if node.kind in (6, 7, 36, 37) else vpool
        out_name = force_name or (
            node.name if is_exterior else canonical_cabin_node_name(node.name, cab_prefix)
        )
        exp = ExportNode(name=out_name)

        if node.kind == 24:
            mg = b3d_mat12_to_gltf_col(node.data["mat"])
            if not is_identity_mat4(mg):
                exp.matrix_gltf = mg
        elif node.kind in (4, 6, 36):
            wref = node.data.get("world_ref", "")
            mg = lookup_mat(wref)
            if mg is not None:
                exp.matrix_gltf = mg
            if not exp.name and wref:
                exp.name = wref if is_exterior else canonical_cabin_node_name(wref, cab_prefix)

        if node.kind == 18:
            tref = node.data.get("target_ref", "")
            xref = node.data.get("transform_ref", "")
            if xref:
                mg = lookup_mat(xref)
                if mg is not None:
                    exp.matrix_gltf = mg
                if not exp.name or exp.name.lower().startswith("refer"):
                    exp.name = xref if is_exterior else canonical_cabin_node_name(xref, cab_prefix)
            if tref and tref.lower() not in visited_links:
                target = name_map.get(tref) or name_map.get(tref.lower())
                if target is not None:
                    sub = visit(target, cur_pool, visited_links + (tref.lower(),))
                    if sub is not None:
                        if not exp.name:
                            exp.name = sub.name
                        exp.children.append(sub)
            return exp if (exp.children or exp.prims_by_mat) else None

        if node.kind in (8, 35):
            faces: List[B3dFace] = node.data.get("faces", [])
            for face in faces:
                if len(face.verts) < 3:
                    continue
                acc = exp.prims_by_mat.setdefault(face.mat_idx, PrimAccum())
                # Fan-triangulate polygon (0, i, i+1).
                base_idx = len(acc.positions)
                poly_pts: List[Tuple[float, float, float]] = []
                poly_nrms: List[Optional[Tuple[float, float, float]]] = []
                poly_uv0: List[Tuple[float, float]] = []
                poly_uv1: List[Optional[Tuple[float, float]]] = []
                for fv in face.verts:
                    if fv.index < 0 or fv.index >= len(cur_pool):
                        break
                    kv = cur_pool[fv.index]
                    poly_pts.append(zup_to_gltf_vec(kv.pos))
                    raw_n = fv.normal if fv.normal is not None else kv.normal
                    poly_nrms.append(zup_to_gltf_vec(raw_n) if raw_n is not None else None)
                    u0 = fv.uvs[0] if len(fv.uvs) >= 1 else kv.uv
                    poly_uv0.append(u0)
                    if len(fv.uvs) >= 2:
                        poly_uv1.append(fv.uvs[1])
                    elif len(kv.extra_uvs) >= 1:
                        poly_uv1.append(kv.extra_uvs[0])
                    else:
                        poly_uv1.append(None)
                if len(poly_pts) < 3:
                    continue
                fn = compute_face_normal(poly_pts[0], poly_pts[1], poly_pts[2])
                any_uv1 = any(u is not None for u in poly_uv1)
                if any_uv1:
                    acc.has_uv1 = True
                for i in range(len(poly_pts)):
                    acc.positions.append(poly_pts[i])
                    acc.normals.append(poly_nrms[i] if poly_nrms[i] is not None else fn)
                    acc.uv0s.append(poly_uv0[i])
                    acc.uv1s.append(poly_uv1[i] if poly_uv1[i] is not None else poly_uv0[i])
                if face.is_strip:
                    for i in range(len(poly_pts) - 2):
                        if i % 2 == 0:
                            acc.indices.extend((base_idx + i, base_idx + i + 1, base_idx + i + 2))
                        else:
                            acc.indices.extend((base_idx + i, base_idx + i + 2, base_idx + i + 1))
                else:
                    for i in range(1, len(poly_pts) - 1):
                        acc.indices.extend((base_idx, base_idx + i, base_idx + i + 1))
            return exp if exp.prims_by_mat else None

        if node.kind == 21:
            low = node.name.lower()
            if is_exterior and low == "testkey":
                return None
            # In B3D, `refer_<Key>` switches share the index of `<Key>` while owning their OWN
            # geometry slots. Only follow `refer_target` if this node itself has empty slots.
            ref_tgt = node.data.get("refer_target")
            has_own_children = any(len(s) > 0 for s in node.slots)
            if ref_tgt and not has_own_children:
                target = name_map.get(ref_tgt) or name_map.get(ref_tgt.lower())
                if target is not None and ref_tgt.lower() not in visited_links:
                    return visit(target, cur_pool, visited_links + (ref_tgt.lower(),))

            # Export DamageFCKey slots 0..2 as Hood / Hood_dmg1 / Hood_dmg2 (cabin mode).
            if not is_exterior and low == "damagefckey":
                slot_names = ["Hood", "Hood_dmg1", "Hood_dmg2"]
                for s_idx, slot in enumerate(node.slots[:3]):
                    grp = ExportNode(name=slot_names[s_idx])
                    for ch in slot:
                        c = visit(ch, cur_pool, visited_links)
                        if c is not None:
                            grp.children.append(c)
                    if grp.children:
                        exp.children.append(grp)
                return exp if exp.children else None

            # GlassKey & RD_Key store their visible mesh in slot 1 (slot 0 is hidden/off).
            if not is_exterior and low in ("glasskey", "rd_key") and len(node.slots) >= 2:
                slot_idx = 1
            elif is_exterior:
                # For exterior trucks, slot 0 is undamaged LOD0 / default state (except headlight key).
                if "headlight" in low or "stoplight" in low or "reverselight" in low:
                    return None
                slot_idx = 0
            else:
                init_i = node.data.get("initial_index", 0)
                slot_idx = init_i if 0 <= init_i < len(node.slots) else 0
            if node.slots and slot_idx < len(node.slots):
                for ch in node.slots[slot_idx]:
                    c = visit(ch, cur_pool, visited_links)
                    if c is not None:
                        exp.children.append(c)
            return exp if exp.children else None

        # LOD nodes (kind 29, and kind 10 sphere distance splits in TRUCKS.B3D):
        # export highest-detail LOD0 (slot 0) so exterior meshes don't double-stack.
        if (node.kind == 29 or (is_exterior and node.kind == 10)) and node.slots:
            for ch in node.slots[0]:
                c = visit(ch, cur_pool, visited_links)
                if c is not None:
                    exp.children.append(c)
            return exp if (exp.children or exp.prims_by_mat) else None

        # Generic container: traverse all slots.
        for slot in node.slots:
            for ch in slot:
                c = visit(ch, cur_pool, visited_links)
                if c is not None:
                    exp.children.append(c)

        if not exp.children and not exp.prims_by_mat:
            return None
        return exp

    res = visit(root, [], ())
    if res is None:
        raise ValueError(f"Node '{root.name}' produced zero geometry")
    _collapse_mesh_wrappers(res)
    if not is_exterior:
        # Add reference MirrorL / MirrorR locator nodes for Blender artists.
        res.children.append(ExportNode(name="MirrorL", matrix_gltf=b3d_mat12_to_gltf_col([1, 0, 0, 0, 1, 0, 0, 0, 1, -0.95, 1.05, 0.05])))
        res.children.append(ExportNode(name="MirrorR", matrix_gltf=b3d_mat12_to_gltf_col([1, 0, 0, 0, 1, 0, 0, 0, 1, 0.95, 1.05, 0.05])))
    return res


def _collapse_mesh_wrappers(node: ExportNode) -> None:
    """Flattens redundant transform-free wrapper nodes onto their named parent (e.g. `Wheel` ->
    `Rule_0` -> `<unnamed>` collapses cleanly so `Wheel`, `Wiper0..2`, `Glass`, `Speed`, `Tacho`,
    `Fuel` directly own their meshes in Blender and `Cabin3dBank`)."""
    for ch in node.children:
        _collapse_mesh_wrappers(ch)
    while len(node.children) == 1 and node.children[0].matrix_gltf is None:
        ch = node.children[0]
        if ch.name != node.name and ch.name in (
            "Wheel",
            "Speed",
            "Tacho",
            "Fuel",
            "Wiper0",
            "Wiper1",
            "Wiper2",
            "Glass",
            "Radar",
            "Hood",
            "Hood_dmg1",
            "Hood_dmg2",
        ):
            break
        for mi, acc in ch.prims_by_mat.items():
            dst = node.prims_by_mat.setdefault(mi, PrimAccum())
            base = len(dst.positions)
            dst.positions.extend(acc.positions)
            dst.normals.extend(acc.normals)
            dst.uv0s.extend(acc.uv0s)
            dst.uv1s.extend(acc.uv1s)
            dst.has_uv1 = dst.has_uv1 or acc.has_uv1
            dst.indices.extend(i + base for i in acc.indices)
        node.children = ch.children


def build_glb(
    root: ExportNode,
    b3d_mat_names: List[str],
    res_pack: SceneResPack,
    fallback_palette: Optional[List[Tuple[int, int, int]]],
) -> bytes:
    bin_buf = bytearray()
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []
    textures: List[Dict[str, Any]] = []
    samplers: List[Dict[str, Any]] = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
    ]
    materials: List[Dict[str, Any]] = []
    meshes: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []

    def pad4() -> None:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)

    def add_bv(raw: bytes, target: Optional[int] = None) -> int:
        pad4()
        off = len(bin_buf)
        bin_buf.extend(raw)
        bv: Dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    res_mat_by_name: Dict[str, ResMaterial] = {m.name.lower(): m for m in res_pack.materials}
    gltf_mat_cache: Dict[int, int] = {}
    gltf_tex_cache: Dict[Tuple[int, Optional[int]], Tuple[int, bool]] = {}

    def get_or_build_tex(tex_idx: int, colorkey: Optional[int]) -> Optional[Tuple[int, bool]]:
        key = (tex_idx, colorkey)
        if key in gltf_tex_cache:
            return gltf_tex_cache[key]
        if tex_idx < 0 or tex_idx >= len(res_pack.textures):
            return None
        tname, blob = res_pack.textures[tex_idx]
        if not blob:
            return None
        try:
            w, h, rgba, has_a = decode_txr_rgba8(
                blob, color_key_rgb565=colorkey, fallback_palette=fallback_palette
            )
        except Exception:
            return None
        png_bytes = encode_rgba_png(w, h, rgba)
        bv = add_bv(png_bytes)
        img_idx = len(images)
        images.append({"bufferView": bv, "mimeType": "image/png", "name": tname})
        tex_out = len(textures)
        textures.append({"sampler": 0, "source": img_idx, "name": tname})
        gltf_tex_cache[key] = (tex_out, has_a)
        return (tex_out, has_a)

    def get_or_build_mat(b3d_mat_idx: int) -> int:
        if b3d_mat_idx in gltf_mat_cache:
            return gltf_mat_cache[b3d_mat_idx]
        mname = (
            b3d_mat_names[b3d_mat_idx]
            if 0 <= b3d_mat_idx < len(b3d_mat_names)
            else f"mat_{b3d_mat_idx}"
        )
        rm = res_mat_by_name.get(mname.lower())
        if rm is None and 0 <= b3d_mat_idx < len(res_pack.materials):
            rm = res_pack.materials[b3d_mat_idx]

        pbr: Dict[str, Any] = {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.82,
        }
        gmat: Dict[str, Any] = {
            "name": mname,
            "doubleSided": True,
            "pbrMetallicRoughness": pbr,
        }
        if rm is not None:
            tex_has_alpha = False
            if rm.has_tex and rm.tex_idx >= 0:
                ck = 0 if rm.is_ttx else None
                tex_res = get_or_build_tex(rm.tex_idx, ck)
                if tex_res is not None:
                    tidx, tex_has_alpha = tex_res
                    pbr["baseColorTexture"] = {"index": tidx}
            if rm.is_transp:
                gmat["alphaMode"] = "BLEND"
                pbr["baseColorFactor"][3] = max(0.05, min(1.0, 1.0 - rm.alpha))
            elif rm.is_ttx or tex_has_alpha:
                gmat["alphaMode"] = "MASK"
                gmat["alphaCutoff"] = 0.5
        out_idx = len(materials)
        materials.append(gmat)
        gltf_mat_cache[b3d_mat_idx] = out_idx
        return out_idx

    def emit_node(en: ExportNode) -> int:
        node_dict: Dict[str, Any] = {"name": en.name}
        if en.matrix_gltf is not None:
            node_dict["matrix"] = [round(v, 7) for v in en.matrix_gltf]

        if en.prims_by_mat:
            prims: List[Dict[str, Any]] = []
            for mat_idx, acc in sorted(en.prims_by_mat.items()):
                if not acc.positions or not acc.indices:
                    continue
                pos_raw = struct.pack(f"<{len(acc.positions) * 3}f", *(c for p in acc.positions for c in p))
                nrm_raw = struct.pack(f"<{len(acc.normals) * 3}f", *(c for n in acc.normals for c in n))
                uv0_raw = struct.pack(f"<{len(acc.uv0s) * 2}f", *(c for u in acc.uv0s for c in u))
                pmin = [min(p[i] for p in acc.positions) for i in range(3)]
                pmax = [max(p[i] for p in acc.positions) for i in range(3)]

                pos_acc = len(accessors)
                accessors.append(
                    {
                        "bufferView": add_bv(pos_raw, 34962),
                        "componentType": 5126,
                        "count": len(acc.positions),
                        "type": "VEC3",
                        "min": pmin,
                        "max": pmax,
                    }
                )
                nrm_acc = len(accessors)
                accessors.append(
                    {
                        "bufferView": add_bv(nrm_raw, 34962),
                        "componentType": 5126,
                        "count": len(acc.normals),
                        "type": "VEC3",
                    }
                )
                uv0_acc = len(accessors)
                accessors.append(
                    {
                        "bufferView": add_bv(uv0_raw, 34962),
                        "componentType": 5126,
                        "count": len(acc.uv0s),
                        "type": "VEC2",
                    }
                )
                attrs: Dict[str, int] = {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv0_acc,
                }
                if acc.has_uv1:
                    uv1_raw = struct.pack(f"<{len(acc.uv1s) * 2}f", *(c for u in acc.uv1s for c in u))
                    uv1_acc = len(accessors)
                    accessors.append(
                        {
                            "bufferView": add_bv(uv1_raw, 34962),
                            "componentType": 5126,
                            "count": len(acc.uv1s),
                            "type": "VEC2",
                        }
                    )
                    attrs["TEXCOORD_1"] = uv1_acc

                use_u32 = len(acc.positions) > 65535
                idx_raw = struct.pack(
                    f"<{len(acc.indices)}{'I' if use_u32 else 'H'}", *acc.indices
                )
                idx_acc = len(accessors)
                accessors.append(
                    {
                        "bufferView": add_bv(idx_raw, 34963),
                        "componentType": 5125 if use_u32 else 5123,
                        "count": len(acc.indices),
                        "type": "SCALAR",
                    }
                )
                prims.append(
                    {
                        "attributes": attrs,
                        "indices": idx_acc,
                        "material": get_or_build_mat(mat_idx),
                    }
                )
            if prims:
                mesh_idx = len(meshes)
                meshes.append({"name": f"{en.name}_mesh", "primitives": prims})
                node_dict["mesh"] = mesh_idx

        my_idx = len(nodes)
        nodes.append(node_dict)
        if en.children:
            child_ids = [emit_node(ch) for ch in en.children]
            nodes[my_idx]["children"] = child_ids
        return my_idx

    root_idx = emit_node(root)
    pad4()

    gltf: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "OpenKOR tools/b3d_to_glb.py"},
        "scene": 0,
        "scenes": [{"name": root.name, "nodes": [root_idx]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = samplers

    json_bytes = bytearray(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    while len(json_bytes) % 4 != 0:
        json_bytes.append(0x20)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    j_chunk = struct.pack("<I4s", len(json_bytes), b"JSON") + bytes(json_bytes)
    b_chunk = struct.pack("<I4s", len(bin_buf), b"BIN\x00") + bytes(bin_buf)
    return header + j_chunk + b_chunk


def find_file_ci(base: Path, *parts: str) -> Optional[Path]:
    cur = base
    for part in parts:
        if not cur.is_dir():
            return None
        target = part.lower()
        found = None
        for entry in cur.iterdir():
            if entry.name.lower() == target:
                found = entry
                break
        if found is None:
            return None
        cur = found
    return cur


def dump_export_tree(node: ExportNode, indent: int = 0) -> None:
    verts = sum(len(a.positions) for a in node.prims_by_mat.values())
    tris = sum(len(a.indices) // 3 for a in node.prims_by_mat.values())
    m_tag = " [mat]" if node.matrix_gltf is not None else ""
    extra = f" ({verts}v, {tris}t)" if verts else ""
    print(f"{'  ' * indent}- {node.name or '<unnamed>'}{m_tag}{extra}")
    for ch in node.children:
        dump_export_tree(ch, indent + 1)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export HT2 CABINES.B3D cabins or TRUCKS.B3D exterior trucks to Blender-ready .glb"
    )
    ap.add_argument("--game-dir", required=True, type=Path, help="Path to retail HT2 game root")
    ap.add_argument("--cabin", default="", help="Cabin root node name in CABINES.B3D (e.g. ZilCab)")
    ap.add_argument("--truck", default="", help="Exterior vehicle node name in TRUCKS.B3D (e.g. Zil)")
    ap.add_argument("-o", "--output", type=Path, help="Output .glb path")
    ap.add_argument("--list", action="store_true", help="List available cabin roots in CABINES.B3D")
    ap.add_argument(
        "--list-trucks",
        action="store_true",
        help="List available top-level vehicle nodes in TRUCKS.B3D",
    )
    ap.add_argument("--dump-tree", action="store_true", help="Print exported node hierarchy")
    args = ap.parse_args(argv)

    exterior_mode = bool(args.truck or args.list_trucks)
    b3d_name = "TRUCKS.B3D" if exterior_mode else "CABINES.B3D"
    res_name = "TRUCKS.RES" if exterior_mode else "CABINES.RES"
    b3d_path = find_file_ci(args.game_dir, "COMMON", b3d_name)
    res_path = find_file_ci(args.game_dir, "COMMON", res_name)
    if b3d_path is None or res_path is None:
        print(
            f"error: COMMON/{b3d_name} or COMMON/{res_name} not found under {args.game_dir}",
            file=sys.stderr,
        )
        return 1

    b3d_mats, top_nodes = parse_b3d(b3d_path.read_bytes())
    res_pack = parse_scene_res(res_path.read_bytes())

    # Optional COMMON/COMMON.RES palette fallback for Index8 .txr files.
    fallback_pal: Optional[List[Tuple[int, int, int]]] = None
    for _, pblob in res_pack.palettes:
        if pblob:
            fallback_pal = parse_plm_palette(pblob)
            if fallback_pal:
                break
    if fallback_pal is None:
        common_res = find_file_ci(args.game_dir, "COMMON", "COMMON.RES")
        if common_res is not None:
            cp = parse_scene_res(common_res.read_bytes())
            for _, pblob in cp.palettes:
                if pblob:
                    fallback_pal = parse_plm_palette(pblob)
                    if fallback_pal:
                        break

    name_map, mat_map = index_all_nodes(top_nodes)
    if args.list_trucks:
        truck_roots = [n.name for n in top_nodes if n.name]
        print(f"Found {len(truck_roots)} top-level nodes in {b3d_path.name}:")
        for tn in sorted(truck_roots):
            print(f"  {tn}")
        return 0

    cab_roots = [n.name for n in top_nodes if n.name.lower().endswith("cab")]
    if args.list:
        print(f"Found {len(cab_roots)} cabins in {b3d_path.name}:")
        for cn in sorted(cab_roots):
            print(f"  {cn}")
        return 0

    req_name = args.truck if exterior_mode else args.cabin
    if not req_name:
        print("error: specify --cabin <Name> or --truck <Name> (or --list / --list-trucks)", file=sys.stderr)
        return 2
    target = name_map.get(req_name) or name_map.get(req_name.lower())
    if target is None:
        avail = sorted(n.name for n in top_nodes if n.name) if exterior_mode else sorted(cab_roots)
        print(
            f"error: node '{req_name}' not found in {b3d_path.name}. Sample: {', '.join(avail[:30])}",
            file=sys.stderr,
        )
        return 1

    cab_prefix = target.name[:-3] if (not exterior_mode and target.name.lower().endswith("cab")) else target.name
    tree = extract_cabin_tree(target, cab_prefix, name_map, mat_map, is_exterior=exterior_mode)
    if args.dump_tree:
        dump_export_tree(tree)

    out_path = args.output or Path(f"{target.name}.glb")
    glb = build_glb(tree, b3d_mats, res_pack, fallback_pal)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(glb)
    print(f"Exported {target.name} -> {out_path} ({len(glb)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
