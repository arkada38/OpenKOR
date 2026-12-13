#!/usr/bin/env python3
"""Packages the `openkor` Mach-O executable into a signed macOS `OpenKOR.app` bundle.

Uses only Python 3.9+ stdlib and built-in macOS command-line tools (`sips`,
`codesign`), requiring zero third-party dependencies.

Usage:
  # Build release binary automatically and create target/macos/OpenKOR.app:
  python3 tools/package_macos_app.py

  # Package a pre-built cross-target binary (e.g. in CI):
  python3 tools/package_macos_app.py \
      --binary target/aarch64-apple-darwin/release/openkor \
      --version 0.1.0 \
      --out-dir dist/pkg
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ICON_PNG = REPO_ROOT / "assets" / "icons" / "app_icon_macos.png"
DEFAULT_OUT_DIR = REPO_ROOT / "target" / "macos"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Standard Apple PNG-backed ICNS OSType chunks (1x + @2x Retina resolutions).
ICNS_ENTRIES: tuple[tuple[bytes, int], ...] = (
    (b"icp4", 16),
    (b"icp5", 32),
    (b"icp6", 64),
    (b"ic07", 128),
    (b"ic08", 256),
    (b"ic09", 512),
    (b"ic10", 1024),
    (b"ic11", 32),
    (b"ic12", 64),
    (b"ic13", 256),
    (b"ic14", 512),
)


def normalize_version(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith(("v", "V")) and len(cleaned) > 1 and cleaned[1].isdigit():
        cleaned = cleaned[1:]
    return cleaned or "0.1.0"


def build_icns(source_png: Path, dest_icns: Path) -> None:
    if not source_png.is_file():
        raise FileNotFoundError(f"macOS icon PNG not found: {source_png}")
    src_bytes = source_png.read_bytes()
    if not src_bytes.startswith(PNG_SIGNATURE):
        raise ValueError(f"Expected PNG image at {source_png}")

    dest_icns.parent.mkdir(parents=True, exist_ok=True)
    png_by_px: dict[int, bytes] = {1024: src_bytes}
    with tempfile.TemporaryDirectory(prefix="openkor_icns_", dir=str(dest_icns.parent)) as tmp:
        tmp_dir = Path(tmp)
        for _, px in ICNS_ENTRIES:
            if px in png_by_px:
                continue
            out_png = tmp_dir / f"icon_{px}.png"
            subprocess.run(
                ["sips", "-z", str(px), str(px), str(source_png), "--out", str(out_png)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            data = out_png.read_bytes()
            if not data.startswith(PNG_SIGNATURE):
                raise RuntimeError(f"sips produced non-PNG data for {px}x{px}")
            png_by_px[px] = data

    chunks = bytearray()
    for ostype, px in ICNS_ENTRIES:
        payload = png_by_px[px]
        chunks += ostype + struct.pack(">I", 8 + len(payload)) + payload

    dest_icns.write_bytes(b"icns" + struct.pack(">I", 8 + len(chunks)) + bytes(chunks))


def package_app(binary: Path, icon_png: Path, out_dir: Path, version: str) -> Path:
    if sys.platform != "darwin":
        raise RuntimeError("tools/package_macos_app.py must be run on macOS (darwin)")
    if not binary.is_file():
        raise FileNotFoundError(f"openkor binary not found: {binary}")

    norm_ver = normalize_version(version)
    bundle_dir = out_dir / "OpenKOR.app"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)

    contents_dir = bundle_dir / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    exe_dest = macos_dir / "openkor"
    shutil.copy2(binary, exe_dest)
    os.chmod(exe_dest, 0o755)

    build_icns(icon_png, resources_dir / "AppIcon.icns")

    info_plist = {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": "OpenKOR",
        "CFBundleExecutable": "openkor",
        "CFBundleIconFile": "AppIcon",
        "CFBundleIdentifier": "com.waizor.openkor",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "OpenKOR",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": norm_ver,
        "CFBundleVersion": norm_ver,
        "LSApplicationCategoryType": "public.app-category.games",
        "LSMinimumSystemVersion": "11.0",
        "NSHighResolutionCapable": True,
        "NSSupportsAutomaticGraphicsSwitching": True,
    }
    with (contents_dir / "Info.plist").open("wb") as fp:
        plistlib.dump(info_plist, fp, sort_keys=True)

    subprocess.run(
        ["codesign", "--force", "--deep", "--sign", "-", str(bundle_dir)],
        check=True,
    )
    subprocess.run(
        ["codesign", "--verify", "--deep", "--strict", str(bundle_dir)],
        check=True,
    )
    return bundle_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Package OpenKOR.app bundle for macOS.")
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="Path to compiled `openkor` binary (builds target/release/openkor if omitted).",
    )
    parser.add_argument(
        "--icon",
        type=Path,
        default=DEFAULT_ICON_PNG,
        help="Path to 1024x1024 source PNG icon (default: assets/icons/app_icon_macos.png).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for OpenKOR.app (default: target/macos).",
    )
    parser.add_argument(
        "--version",
        default="0.1.0",
        help="Bundle version string (default: 0.1.0).",
    )
    args = parser.parse_args()

    binary = args.binary
    if binary is None:
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--manifest-path",
                str(REPO_ROOT / "Cargo.toml"),
                "-p",
                "openkor-app",
                "--bin",
                "openkor",
            ],
            check=True,
        )
        binary = REPO_ROOT / "target" / "release" / "openkor"

    bundle = package_app(binary, args.icon, args.out_dir, args.version)
    print(f"[OK] Packaged signed macOS bundle: {bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
