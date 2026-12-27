#!/usr/bin/env python3
"""Pure-stdlib GPU regression harness, A|B|diff comparator, and --magenta analyzer for OpenKOR.

Zero third-party dependencies (implements full PNG scanline unfiltering 0..=4 + PPM P6).
Subcommands:
  run      Launch `openkor --benchmark <cutscene>` into an output directory without modifying game files.
  compare  Compare two run directories (`frametimes.csv`, `report.json`, and PNG/PPM snapshots -> `A | B | diff`).
  magenta  Analyze undrawn `#FF00FF` pixels and `color_clears` in a run directory, emitting `_hl.png` highlights.
  --self-test  Run built-in unit tests for PNG codec, unfiltering 0..=4, compare, and magenta analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass
class RgbImage:
    width: int
    height: int
    rgb: bytes  # length == width * height * 3


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png_rgb(path: Path) -> RgbImage:
    """Decode non-interlaced 8-bit RGB/RGBA/Grayscale PNG with full scanline unfiltering (0..=4)."""
    data = path.read_bytes()
    if len(data) < 8 or data[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path}: invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    saw_ihdr = False
    idat_chunks: list[bytes] = []

    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        chunk_start = pos + 8
        chunk_end = chunk_start + length
        if chunk_end + 4 > len(data):
            raise ValueError(f"{path}: truncated PNG chunk {kind!r}")
        payload = data[chunk_start:chunk_end]
        pos = chunk_end + 4

        if kind == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if comp != 0 or flt != 0 or interlace != 0:
                raise ValueError(
                    f"{path}: unsupported PNG header (comp={comp}, flt={flt}, interlace={interlace})"
                )
            if bit_depth != 8:
                raise ValueError(f"{path}: unsupported bit depth {bit_depth} (expected 8)")
            saw_ihdr = True
        elif kind == b"IDAT":
            idat_chunks.append(payload)
        elif kind == b"IEND":
            break

    if not saw_ihdr or width <= 0 or height <= 0:
        raise ValueError(f"{path}: missing or invalid IHDR")

    bpp_map = {0: 1, 2: 3, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"{path}: unsupported color_type {color_type}")
    bpp = bpp_map[color_type]

    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * bpp
    expected_len = height * (stride + 1)
    if len(raw) < expected_len:
        raise ValueError(f"{path}: truncated IDAT ({len(raw)} < {expected_len})")

    recon = bytearray(height * stride)
    prev_row = bytearray(stride)
    for y in range(height):
        src_off = y * (stride + 1)
        flt_type = raw[src_off]
        row = bytearray(raw[src_off + 1 : src_off + 1 + stride])
        if flt_type == 0:
            pass
        elif flt_type == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt_type == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev_row[i]) & 0xFF
        elif flt_type == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif flt_type == 4:  # Paeth
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"{path}: invalid PNG filter type {flt_type} on row {y}")
        recon[y * stride : (y + 1) * stride] = row
        prev_row = row

    if color_type == 2:
        return RgbImage(width, height, bytes(recon))
    rgb = bytearray(width * height * 3)
    if color_type == 6:
        for i in range(width * height):
            rgb[i * 3 : i * 3 + 3] = recon[i * 4 : i * 4 + 3]
    else:  # Grayscale
        for i, v in enumerate(recon):
            rgb[i * 3] = v
            rgb[i * 3 + 1] = v
            rgb[i * 3 + 2] = v
    return RgbImage(width, height, bytes(rgb))


def read_ppm_rgb(path: Path) -> RgbImage:
    """Decode binary P6 PPM image."""
    raw = path.read_bytes()
    if not raw.startswith(b"P6"):
        raise ValueError(f"{path}: not a P6 PPM file")
    tokens: list[bytes] = []
    i = 2
    n = len(raw)
    while len(tokens) < 3 and i < n:
        while i < n and raw[i] in b" \t\r\n":
            i += 1
        if i < n and raw[i] == ord("#"):
            while i < n and raw[i] != ord("\n"):
                i += 1
            continue
        start = i
        while i < n and raw[i] not in b" \t\r\n":
            i += 1
        if i > start:
            tokens.append(raw[start:i])
    if len(tokens) < 3 or i >= n:
        raise ValueError(f"{path}: malformed PPM header")
    width, height, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if maxval != 255:
        raise ValueError(f"{path}: unsupported PPM maxval {maxval}")
    i += 1  # single whitespace after maxval
    pixels = raw[i : i + width * height * 3]
    if len(pixels) != width * height * 3:
        raise ValueError(f"{path}: truncated PPM payload")
    return RgbImage(width, height, pixels)


def read_image(path: Path) -> RgbImage:
    if path.suffix.lower() == ".ppm":
        return read_ppm_rgb(path)
    return read_png_rgb(path)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def write_png_rgb(path: Path, img: RgbImage) -> None:
    """Encode 24-bit RGB PNG using pure Python stdlib zlib."""
    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, 2, 0, 0, 0)
    stride = img.width * 3
    raw = bytearray(img.height * (stride + 1))
    for y in range(img.height):
        dst = y * (stride + 1)
        raw[dst] = 0
        raw[dst + 1 : dst + 1 + stride] = img.rgb[y * stride : (y + 1) * stride]
    compressed = zlib.compress(bytes(raw), level=6)
    out = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(out)


def diff_images(a: RgbImage, b: RgbImage) -> tuple[int, tuple[int, int, int, int], RgbImage]:
    """Compare two same-sized RGB images, returning (diff_pixels, bbox, side-by-side A|B|diff)."""
    w, h = a.width, a.height
    out_w = w * 3
    out = bytearray(out_w * h * 3)
    diff_px = 0
    min_x, min_y, max_x, max_y = w, h, -1, -1

    for y in range(h):
        row_a = a.rgb[y * w * 3 : (y + 1) * w * 3]
        row_b = b.rgb[y * w * 3 : (y + 1) * w * 3]
        dst_row = y * out_w * 3
        out[dst_row : dst_row + w * 3] = row_a
        out[dst_row + w * 3 : dst_row + w * 6] = row_b
        diff_base = dst_row + w * 6
        for x in range(w):
            o = x * 3
            dr = abs(row_a[o] - row_b[o])
            dg = abs(row_a[o + 1] - row_b[o + 1])
            db = abs(row_a[o + 2] - row_b[o + 2])
            if dr or dg or db:
                diff_px += 1
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
                mag = min(255, max(dr, dg, db) * 4)
                out[diff_base + o] = mag
                out[diff_base + o + 1] = min(255, dg * 4)
                out[diff_base + o + 2] = min(255, db * 2)
            else:
                out[diff_base + o] = row_a[o] // 4
                out[diff_base + o + 1] = row_a[o + 1] // 4
                out[diff_base + o + 2] = row_a[o + 2] // 4

    bbox = (min_x, min_y, max_x, max_y) if diff_px > 0 else (0, 0, 0, 0)
    return diff_px, bbox, RgbImage(out_w, h, bytes(out))


def highlight_magenta(img: RgbImage) -> tuple[int, RgbImage]:
    """Highlight undrawn magenta pixels (R>=250, G<=5, B>=250) in bright green over dimmed frame."""
    out = bytearray(len(img.rgb))
    count = 0
    for i in range(0, len(img.rgb), 3):
        r, g, b = img.rgb[i], img.rgb[i + 1], img.rgb[i + 2]
        if r >= 250 and g <= 5 and b >= 250:
            out[i] = 0
            out[i + 1] = 255
            out[i + 2] = 0
            count += 1
        else:
            out[i] = r // 3
            out[i + 1] = g // 3
            out[i + 2] = b // 3
    return count, RgbImage(img.width, img.height, bytes(out))


def _load_csv(run_dir: Path) -> list[dict[str, str]]:
    csv_path = run_dir / "frametimes.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"missing {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_report(run_dir: Path) -> dict | None:
    rp = run_dir / "report.json"
    if not rp.is_file():
        return None
    return json.loads(rp.read_text(encoding="utf-8"))


def _compact_ranges(nums: Iterable[int]) -> list[str]:
    spans: list[list[int]] = []
    for n in sorted(nums):
        if spans and n == spans[-1][1] + 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    return [f"{a}-{b}" if a != b else f"{a}" for a, b in spans]


def cmd_run(args: argparse.Namespace) -> int:
    exe = Path(args.exe) if args.exe else (
        REPO_ROOT / "target" / "release" / ("openkor.exe" if os.name == "nt" else "openkor")
    )
    if not exe.is_file():
        print(f"error: openkor executable not found at {exe}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "target" / "gpu_harness" / args.name
    )
    cmd = [
        str(exe),
        "--game-dir",
        str(Path(args.game_dir).resolve()),
        "--benchmark",
        args.cutscene,
        "--out-dir",
        str(out_dir),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
    ]
    if args.max_frames is not None:
        cmd += ["--max-frames", str(args.max_frames)]
    if args.shot_every is not None:
        cmd += ["--shot-every", str(args.shot_every)]
    if args.msaa is not None:
        cmd += ["--msaa", str(args.msaa)]
    if args.export_trace:
        cmd.append("--export-trace")
    if args.no_readback:
        cmd.append("--no-readback")
    if args.magenta:
        cmd.append("--magenta")
    if args.debug_view:
        cmd += ["--debug-view", args.debug_view]
    if args.extra_args:
        cmd.extend(args.extra_args)

    proc = subprocess.run(cmd)
    return proc.returncode


def cmd_compare(args: argparse.Namespace) -> int:
    dir_a = Path(args.dir_a)
    dir_b = Path(args.dir_b)
    if not dir_a.is_dir() or not dir_b.is_dir():
        print("error: both run directories must exist", file=sys.stderr)
        return 2

    rows_a = {int(r["frame"]): r for r in _load_csv(dir_a)}
    rows_b = {int(r["frame"]): r for r in _load_csv(dir_b)}
    common = sorted(set(rows_a) & set(rows_b))
    ok = set(rows_a) == set(rows_b)

    state_diffs = [f for f in common if rows_a[f]["state_hash"] != rows_b[f]["state_hash"]]
    img_diffs = [f for f in common if rows_a[f]["img_hash"] != rows_b[f]["img_hash"]]

    print(f"frames: A={len(rows_a)} B={len(rows_b)} common={len(common)}")
    print(f"state_hash differing: {len(state_diffs)}")
    if state_diffs:
        ok = False
        print("  state spans:", " ".join(_compact_ranges(state_diffs)[:30]))
    print(f"img_hash differing:   {len(img_diffs)}")
    if img_diffs:
        print("  img spans:  ", " ".join(_compact_ranges(img_diffs)[:30]))
        if not args.allow_image_diff:
            ok = False

    rep_a = _load_report(dir_a)
    rep_b = _load_report(dir_b)
    if rep_a and rep_b:
        da = rep_b["frame_avg_ms"] - rep_a["frame_avg_ms"]
        dp = rep_b["frame_p95_ms"] - rep_a["frame_p95_ms"]
        print(
            f"timing: avg {rep_a['frame_avg_ms']:.2f} -> {rep_b['frame_avg_ms']:.2f} ms ({da:+.2f}), "
            f"P95 {rep_a['frame_p95_ms']:.2f} -> {rep_b['frame_p95_ms']:.2f} ms ({dp:+.2f})"
        )
        ga, gb = rep_a.get("gpu_wall_avg_ms"), rep_b.get("gpu_wall_avg_ms")
        if ga is not None and gb is not None:
            print(f"gpu_wall: {ga:.2f} -> {gb:.2f} ms ({gb - ga:+.2f})")

    snaps_a = {
        p.stem: p
        for p in sorted(dir_a.iterdir())
        if p.suffix.lower() in (".png", ".ppm") and not p.stem.endswith("_hl")
    }
    snaps_b = {
        p.stem: p
        for p in sorted(dir_b.iterdir())
        if p.suffix.lower() in (".png", ".ppm") and not p.stem.endswith("_hl")
    }
    diff_out = Path(args.diff_dir) if args.diff_dir else (dir_b / "diff")
    struct_bad_snaps = 0
    pixel_diff_snaps = 0
    for name in sorted(set(snaps_a) | set(snaps_b)):
        if name not in snaps_a or name not in snaps_b:
            print(f"  {name}: missing in {'A' if name not in snaps_a else 'B'}")
            struct_bad_snaps += 1
            continue
        ia = read_image(snaps_a[name])
        ib = read_image(snaps_b[name])
        if (ia.width, ia.height) != (ib.width, ib.height):
            print(f"  {name}: size mismatch {ia.width}x{ia.height} vs {ib.width}x{ib.height}")
            struct_bad_snaps += 1
            continue
        if ia.rgb == ib.rgb:
            continue
        diff_px, bbox, side = diff_images(ia, ib)
        if diff_px > 0:
            pixel_diff_snaps += 1
            diff_out.mkdir(parents=True, exist_ok=True)
            out_path = diff_out / f"{name}_diff.png"
            write_png_rgb(out_path, side)
            print(
                f"  {name}: DIFF {diff_px} px bbox={bbox[0]},{bbox[1]}-{bbox[2]},{bbox[3]} -> {out_path}"
            )
    total_bad = struct_bad_snaps + pixel_diff_snaps
    print(f"snapshots: compared={len(set(snaps_a) & set(snaps_b))} differing={total_bad}")
    if struct_bad_snaps > 0 or (pixel_diff_snaps > 0 and not args.allow_image_diff):
        ok = False
    print("RESULT:", "SAME" if ok else "DIFFERENT")
    return 0 if ok else 1


def cmd_magenta(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"error: run directory not found: {run_dir}", file=sys.stderr)
        return 2
    rows = _load_csv(run_dir)
    mag_rows = [r for r in rows if int(r.get("magenta_px", "0")) > 0]
    clear_counts = [int(r.get("color_clears", "0")) for r in rows]
    print(f"===== {run_dir}")
    print(
        f"frames={len(rows)} with_magenta={len(mag_rows)} "
        f"max_magenta_px={max((int(r['magenta_px']) for r in mag_rows), default=0)} "
        f"color_clears(min/max)={min(clear_counts, default=0)}/{max(clear_counts, default=0)}"
    )
    if mag_rows:
        frames = [int(r["frame"]) for r in mag_rows]
        print("  magenta frame spans:", " ".join(_compact_ranges(frames)[:40]))

    if not args.no_png:
        mag_by_frame = {int(r["frame"]): int(r.get("magenta_px", "0")) for r in rows}
        for p in sorted(run_dir.iterdir()):
            if p.suffix.lower() not in (".png", ".ppm") or p.stem.endswith("_hl"):
                continue
            if p.stem.startswith("shot_"):
                tail = p.stem[5:]
                if tail.isdigit() and mag_by_frame.get(int(tail)) == 0:
                    continue
            img = read_image(p)
            cnt, hl = highlight_magenta(img)
            if cnt > 0:
                hl_path = p.with_name(f"{p.stem}_hl.png")
                write_png_rgb(hl_path, hl)
                print(f"  {p.name}: {cnt} magenta px -> {hl_path.name}")
    return 0


def _write_png_with_filter(path: Path, img: RgbImage, filter_type: int) -> None:
    """Helper for --self-test: encode RGB PNG using an explicit scanline filter 0..=4."""
    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, 2, 0, 0, 0)
    stride = img.width * 3
    bpp = 3
    raw = bytearray()
    prev = bytes(stride)
    for y in range(img.height):
        cur = img.rgb[y * stride : (y + 1) * stride]
        raw.append(filter_type)
        for i in range(stride):
            a = cur[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if filter_type == 0:
                val = cur[i]
            elif filter_type == 1:
                val = (cur[i] - a) & 0xFF
            elif filter_type == 2:
                val = (cur[i] - b) & 0xFF
            elif filter_type == 3:
                val = (cur[i] - ((a + b) >> 1)) & 0xFF
            else:
                val = (cur[i] - _paeth_predictor(a, b, c)) & 0xFF
            raw.append(val)
        prev = cur
    out = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(out)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="openkor_gpu_harness_test_") as tmp:
        root = Path(tmp)
        # 1. PNG decode round-trip across ALL 5 scanline filters (0..=4), including Sub (1).
        w, h = 11, 7
        pixels = bytearray()
        for y in range(h):
            for x in range(w):
                pixels.extend([(x * 23 + y * 17) & 0xFF, (x * 7 + y * 31) & 0xFF, (x * 13 + y * 5) & 0xFF])
        orig = RgbImage(w, h, bytes(pixels))
        for flt in range(5):
            p = root / f"flt_{flt}.png"
            _write_png_with_filter(p, orig, flt)
            dec = read_png_rgb(p)
            assert dec.width == w and dec.height == h and dec.rgb == orig.rgb, (
                f"PNG filter {flt} round-trip mismatch"
            )

        # 2. compare SAME vs DIFFERENT + A|B|diff PNG emission + --allow-image-diff.
        dir_a = root / "run_a"
        dir_b = root / "run_b"
        dir_a.mkdir()
        dir_b.mkdir()
        csv_hdr = "frame,frame_ms,cpu_ms,gpu_wall_ms,draws_3d,img_hash,state_hash,magenta_px,color_clears\n"
        (dir_a / "frametimes.csv").write_text(
            csv_hdr + "1,5.0,2.0,3.0,100,00000000000000aa,00000000000000bb,0,1\n", encoding="utf-8"
        )
        (dir_b / "frametimes.csv").write_text(
            csv_hdr + "1,4.5,1.8,2.5,100,00000000000000aa,00000000000000bb,0,1\n", encoding="utf-8"
        )
        write_png_rgb(dir_a / "shot_0001.png", orig)
        write_png_rgb(dir_b / "shot_0001.png", orig)
        assert cmd_compare(
            argparse.Namespace(dir_a=str(dir_a), dir_b=str(dir_b), allow_image_diff=False, diff_dir=None)
        ) == 0

        # Mutate one pixel in dir_b -> DIFFERENT (exit 1) and writes A|B|diff PNG.
        mod_px = bytearray(orig.rgb)
        mod_px[0] = (mod_px[0] + 120) & 0xFF
        write_png_rgb(dir_b / "shot_0001.png", RgbImage(w, h, bytes(mod_px)))
        (dir_b / "frametimes.csv").write_text(
            csv_hdr + "1,4.5,1.8,2.5,100,00000000000000cc,00000000000000bb,0,1\n", encoding="utf-8"
        )
        assert cmd_compare(
            argparse.Namespace(dir_a=str(dir_a), dir_b=str(dir_b), allow_image_diff=False, diff_dir=None)
        ) == 1
        diff_png = dir_b / "diff" / "shot_0001_diff.png"
        assert diff_png.is_file()
        diff_img = read_png_rgb(diff_png)
        assert diff_img.width == w * 3 and diff_img.height == h
        # With --allow-image-diff and matching state_hash, compare exits 0.
        assert cmd_compare(
            argparse.Namespace(dir_a=str(dir_a), dir_b=str(dir_b), allow_image_diff=True, diff_dir=None)
        ) == 0
        # Missing snapshot must still fail even with --allow-image-diff.
        (dir_b / "shot_0001.png").unlink()
        assert cmd_compare(
            argparse.Namespace(dir_a=str(dir_a), dir_b=str(dir_b), allow_image_diff=True, diff_dir=None)
        ) == 1
        write_png_rgb(dir_b / "shot_0001.png", RgbImage(w, h, bytes(mod_px)))

        # Equal-length CSVs with mismatched frame IDs must return DIFFERENT (exit 1).
        (dir_b / "frametimes.csv").write_text(
            csv_hdr + "2,4.5,1.8,2.5,100,00000000000000aa,00000000000000bb,0,1\n", encoding="utf-8"
        )
        assert cmd_compare(
            argparse.Namespace(dir_a=str(dir_a), dir_b=str(dir_b), allow_image_diff=True, diff_dir=None)
        ) == 1

        # 3. magenta analyzer highlights (252,0,252) as bright green (0,255,0) in _hl.png.
        mag_px = bytearray(orig.rgb)
        mag_px[0:3] = bytes([252, 0, 252])
        write_png_rgb(dir_b / "shot_0001.png", RgbImage(w, h, bytes(mag_px)))
        (dir_b / "frametimes.csv").write_text(
            csv_hdr + "1,4.5,1.8,2.5,100,00000000000000cc,00000000000000bb,1,1\n", encoding="utf-8"
        )
        assert cmd_magenta(argparse.Namespace(run_dir=str(dir_b), no_png=False)) == 0
        hl = read_png_rgb(dir_b / "shot_0001_hl.png")
        assert tuple(hl.rgb[0:3]) == (0, 255, 0)

    print("gpu_harness.py self-test: PASS")
    return 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return run_self_test()

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run openkor --benchmark into an output directory")
    p_run.add_argument("--name", required=True, help="Run name under target/gpu_harness/<name>")
    p_run.add_argument("--game-dir", default=os.environ.get("OPENKOR_GAME_DIR", "../game"))
    p_run.add_argument("--cutscene", default="yuzhny_night_rain")
    p_run.add_argument("--exe", help="Path to openkor binary (default: target/release/openkor)")
    p_run.add_argument("--out-dir", help="Explicit output directory")
    p_run.add_argument("--width", type=int, default=1280)
    p_run.add_argument("--height", type=int, default=720)
    p_run.add_argument("--max-frames", type=int)
    p_run.add_argument("--shot-every", type=int)
    p_run.add_argument("--msaa", type=int, choices=[1, 2, 4])
    p_run.add_argument("--export-trace", action="store_true")
    p_run.add_argument("--no-readback", action="store_true")
    p_run.add_argument("--magenta", action="store_true")
    p_run.add_argument("--debug-view", help="Comma-separated 1..=4 debug view names")
    p_run.add_argument("extra_args", nargs="*", help="Extra flags forwarded to openkor after `--`")

    p_cmp = sub.add_parser("compare", help="Compare two GPU harness run directories")
    p_cmp.add_argument("dir_a")
    p_cmp.add_argument("dir_b")
    p_cmp.add_argument("--allow-image-diff", action="store_true")
    p_cmp.add_argument("--diff-dir")

    p_mag = sub.add_parser("magenta", help="Analyze undrawn magenta pixels and color clears")
    p_mag.add_argument("run_dir")
    p_mag.add_argument("--no-png", action="store_true")

    args = p.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "magenta":
        return cmd_magenta(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
